"""
Street View utility asset detection and geolocation

Cleaned-up version of a freelance client project. The pipeline:
  1. Samples points along a road network and pulls Google Street View images at each point
  2. Detects poles and chamber lids with fine-tuned Detectron2 (Faster R-CNN) models
  3. Estimates each asset's lat/lon from the camera position, heading and bounding-box geometry
  4. Classifies pole attributes, counts wires (Mask R-CNN), and classifies chamber lid type
  5. Writes the results to a PostgreSQL database

Client data, credentials and trained weights are not included. Configure via environment variables:
  GSV_API_KEY, PG_HOST, PG_PORT, PG_USER, PG_PASSWORD, PG_DATABASE, WEIGHTS_DIR

Requirements: detectron2, torch, opencv-python, osmnx, google-streetview, psycopg2
"""

import glob
import math
import os

import cv2
import psycopg2
import google_streetview.api
import google_streetview.helpers
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

EARTH_RADIUS_KM = 6378.1
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", "weights")

# Class indices from the training exports. Roboflow COCO exports reserve index 0
# for the parent category, which is why NUM_CLASSES is (real classes + 1) and
# attribute lookups subtract 1.
POLE_CLASS = 3
CHAMBER_CLASS = 1
POLE_ATTRIBUTES = ["ASN", "CappingSpace", "Crown", "Ladder", "Non-Radial", "Radial"]
LID_TYPES = ["Cast Iron", "Composite", "Concrete"]

# Assumed real-world widths (mm) and empirically tuned scale factors used by the
# distance heuristic. These were tuned by hand on the client's sample routes.
POLE_WIDTH_MM, POLE_SCALE = 15000, 95
CHAMBER_WIDTH_MM, CHAMBER_SCALE = 1000, 57


# ---------------------------------------------------------------- geometry

def path_length_m(lat1, lng1, lat2, lng2):
    """Haversine distance in meters between two lat/lon points."""
    r = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlng = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlng / 2) ** 2
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def destination(lat, lng, bearing_rad, distance_km):
    """Point reached from (lat, lng) after travelling distance_km on a bearing."""
    lat1, lon1 = math.radians(lat), math.radians(lng)
    d = distance_km / EARTH_RADIUS_KM
    lat2 = math.asin(math.sin(lat1) * math.cos(d) + math.cos(lat1) * math.sin(d) * math.cos(bearing_rad))
    lon2 = lon1 + math.atan2(math.sin(bearing_rad) * math.sin(d) * math.cos(lat1),
                             math.cos(d) - math.sin(lat1) * math.sin(lat2))
    return math.degrees(lat2), math.degrees(lon2)


def bearing_deg(lat1, lng1, lat2, lng2):
    """Initial bearing in degrees from point 1 to point 2."""
    start_lat, end_lat = math.radians(lat1), math.radians(lat2)
    dlong = math.radians(lng2 - lng1)
    dphi = math.log(math.tan(end_lat / 2 + math.pi / 4) / math.tan(start_lat / 2 + math.pi / 4))
    if abs(dlong) > math.pi:
        dlong = -(2 * math.pi - dlong) if dlong > 0 else 2 * math.pi + dlong
    return (math.degrees(math.atan2(dlong, dphi)) + 360) % 360


def points_along_line(lat1, lng1, lat2, lng2, interval_m=10):
    """Evenly spaced points every interval_m meters between two coordinates."""
    brng = math.radians(bearing_deg(lat1, lng1, lat2, lng2))
    steps = int(path_length_m(lat1, lng1, lat2, lng2) // interval_m)
    pts = [(lat1, lng1)]
    pts += [destination(lat1, lng1, brng, (i + 1) * interval_m / 1000) for i in range(steps)]
    pts.append((lat2, lng2))
    return pts


def estimate_distance_m(box, img_w, img_h, object_width_mm, scale):
    """Heuristic distance to an object from the angle its box subtends,
    measured from a point near the bottom-center of the image (camera height)."""
    x0, _, x1, y1 = box
    box_h = abs(y1 - box[1])
    base_x, base_y = img_w / 2, 0.9 * img_h
    top_y = y1 - box_h / 7
    angle_right = 90 + math.degrees(math.atan2(base_x - x1, base_y - top_y))
    angle_left = 90 - math.degrees(math.atan2(base_x - x0, base_y - top_y))
    total_angle = angle_right + angle_left
    return object_width_mm * scale / total_angle / 1000


def locate_object(box, img_w, img_h, cam_lat, cam_lng, heading_deg, object_width_mm, scale):
    """Estimate an object's lat/lon from the camera position, heading and its box."""
    x0, y0, x1, y1 = box
    mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
    offset = math.atan(abs(mid_x - img_w / 2) / (img_h - mid_y))
    heading = math.radians(heading_deg)
    angle = heading - offset if mid_x < img_w / 2 else heading + offset
    dist_km = estimate_distance_m(box, img_w, img_h, object_width_mm, scale) / 1000
    return destination(cam_lat, cam_lng, angle, dist_km)


# ---------------------------------------------------------------- models

def load_predictor(config_name, weights_file, num_classes, score_thresh):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_name))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
    cfg.MODEL.WEIGHTS = os.path.join(WEIGHTS_DIR, weights_file)
    return DefaultPredictor(cfg)


def load_models():
    frcnn = "COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml"
    return {
        "assets": load_predictor(frcnn, "assets.pth", num_classes=5, score_thresh=0.7),
        "pole_attributes": load_predictor(frcnn, "pole_attributes.pth", num_classes=7, score_thresh=0.7),
        "wires": load_predictor("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
                                "wires.pth", num_classes=2, score_thresh=0.2),
        "lid_types": load_predictor(frcnn, "lid_types.pth", num_classes=4, score_thresh=0.2),
    }


# ---------------------------------------------------------------- pipeline

def fetch_street_view(points, out_dir="images"):
    """Download Street View images at each point, 4 headings x 4 pitches."""
    apiargs = {
        "location": ";".join(f"{lat},{lng}" for lat, lng in points),
        "size": "640x640",
        "heading": "0;90;180;270",
        "fov": "90",
        "pitch": "-60;-45;-30;0",
        "radius": "50",
        "key": os.environ["GSV_API_KEY"],
    }
    api_list = google_streetview.helpers.api_list(apiargs)
    google_streetview.api.results(api_list).download_links(out_dir)
    return api_list


def crop_with_margin(im, box, margin=0.2, keep_top=False):
    h_img, w_img = im.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = max(0, int(x0 - bw * margin)), min(w_img, int(x1 + bw * margin))
    y0, y1 = max(0, int(y0 - bh * margin)), min(h_img, int(y1 + bh * margin))
    # Poles keep everything above the box so the pole top and fittings stay in frame
    return im[:y1, x0:x1] if keep_top else im[y0:y1, x0:x1]


def detect_assets(image_dir, api_list, models):
    """Detect poles and chambers, geolocate them and return cropped images."""
    poles, chambers = [], []
    paths = glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))
    for path in paths:
        # google_streetview names files gsv_<index>.jpg, matching api_list order
        idx = int(os.path.basename(path).split("_")[1].split(".")[0])
        meta = api_list[idx]
        cam_lat, cam_lng = map(float, meta["location"].split(","))
        heading = float(meta["heading"])

        im = cv2.imread(path)
        h, w = im.shape[:2]
        inst = models["assets"](im)["instances"].to("cpu")
        for cls, box in zip(inst.pred_classes.tolist(), inst.pred_boxes.tensor.numpy()):
            if cls == POLE_CLASS:
                loc = locate_object(box, w, h, cam_lat, cam_lng, heading, POLE_WIDTH_MM, POLE_SCALE)
                poles.append({"crop": crop_with_margin(im, box, keep_top=True), "location": loc})
            elif cls == CHAMBER_CLASS:
                loc = locate_object(box, w, h, cam_lat, cam_lng, heading, CHAMBER_WIDTH_MM, CHAMBER_SCALE)
                chambers.append({"crop": crop_with_margin(im, box), "location": loc})
    return poles, chambers


def count_classes(predictor, im, n):
    counts = [0] * n
    for cls in predictor(im)["instances"].pred_classes.tolist():
        counts[cls - 1] += 1
    return counts


def describe_poles(poles, models):
    for pole in poles:
        attrs = dict(zip(POLE_ATTRIBUTES, count_classes(models["pole_attributes"], pole["crop"], 6)))
        pole["pole_type"] = "ASN" if attrs["ASN"] else "Extended"
        pole["ring_head"] = "Radial" if attrs["Radial"] else "Non-Radial" if attrs["Non-Radial"] else "None"
        pole["ladders"] = attrs["Ladder"]
        pole["capping"] = attrs["CappingSpace"]
        pole["wires"] = len(models["wires"](pole["crop"])["instances"])
    return poles


def describe_chambers(chambers, models):
    described = []
    for chamber in chambers:
        counts = count_classes(models["lid_types"], chamber["crop"], 3)
        if any(counts):
            chamber["lid_type"] = next(t for t, c in zip(LID_TYPES, counts) if c)
            described.append(chamber)
    return described


def write_to_db(poles, chambers):
    conn = psycopg2.connect(
        host=os.environ["PG_HOST"], port=os.environ.get("PG_PORT", "5432"),
        user=os.environ["PG_USER"], password=os.environ["PG_PASSWORD"],
        dbname=os.environ["PG_DATABASE"],
    )
    with conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS pole_data (
            id SERIAL PRIMARY KEY, pole_type VARCHAR(10), ring_head VARCHAR(15),
            wires INT, ladders INT, capping INT, lat DOUBLE PRECISION, lon DOUBLE PRECISION)""")
        cur.execute("""CREATE TABLE IF NOT EXISTS chamber_data (
            id SERIAL PRIMARY KEY, lid_type VARCHAR(15),
            lat DOUBLE PRECISION, lon DOUBLE PRECISION)""")
        for p in poles:
            cur.execute(
                "INSERT INTO pole_data (pole_type, ring_head, wires, ladders, capping, lat, lon) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (p["pole_type"], p["ring_head"], p["wires"], p["ladders"], p["capping"], *p["location"]),
            )
        for c in chambers:
            cur.execute("INSERT INTO chamber_data (lid_type, lat, lon) VALUES (%s, %s, %s)",
                        (c["lid_type"], *c["location"]))
    conn.close()


def run(start, end, interval_m=10, image_dir="images"):
    points = points_along_line(*start, *end, interval_m=interval_m)
    api_list = fetch_street_view(points, image_dir)
    models = load_models()
    poles, chambers = detect_assets(image_dir, api_list, models)
    poles = describe_poles(poles, models)
    chambers = describe_chambers(chambers, models)
    write_to_db(poles, chambers)
    print(f"Wrote {len(poles)} poles and {len(chambers)} chambers")


if __name__ == "__main__":
    # Example route: two points on a street, sampled every 10 m
    run(start=(51.8861374, -0.4183039), end=(51.8875357, -0.4131891))
