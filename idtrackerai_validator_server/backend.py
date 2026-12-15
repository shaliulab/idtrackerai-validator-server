import os.path
import glob
import traceback
import json
import datetime
import tempfile
import logging
import sqlite3
import math
import re
from idtrackerai_validator_server import zt_origin
from pathlib import Path

import webcolors
import cv2
import numpy as np
import pandas as pd
from idtrackerai_validator_server.compat import HAS_IMGSTORE, HAS_IDTRACKERAI, get_spaced_colors

if HAS_IMGSTORE:
    from imgstore.interface import VideoCapture
else:
    from idtrackerai_validator_server.lite_store import LiteVideoCapture as VideoCapture
if HAS_IDTRACKERAI:
    from idtrackerai.animals_detection.segmentation import _process_frame

from idtrackerai_validator_server.experiments import to_flat, to_relpath, experiment_folder
from idtrackerai_validator_server.lite_store import LiteVideoCapture
from idtrackerai_validator_server.exchange_bundle import bundle_info

logger=logging.getLogger(__name__)

RED=webcolors.name_to_rgb("red")[::-1]
GREEN=webcolors.name_to_rgb("green")[::-1]
BLACK=webcolors.name_to_rgb("black")[::-1]


def process_config(config):

    min_area=config["_area"]["value"][0]
    max_area=config["_area"]["value"][1]   

    user_defined_parameters = {
        "number_of_animals": int(config["_number_of_animals"]["value"]),
        "min_threshold": config["_intensity"]["value"][0],
        "max_threshold": config["_intensity"]["value"][1],
        "min_area": min_area,
        "max_area": max_area,
        "check_segmentation": True,
        "tracking_interval": [0, math.inf],
        "apply_ROI": True,
        "rois": config["_roi"]["value"],
        "subtract_bkg": False,
        "bkg_model": None,
        "resolution_reduction": config["_resreduct"]["value"],
        "identity_transfer": False,
        "identification_image_size": None,
    }

    assert not isinstance(min_area, str), f"{min_area}"
    assert not isinstance(max_area, str), f"{max_area}"
            
    return user_defined_parameters


def process_frame(frame, config):
    """
    Generate the contours that idtrackerai would obtain using the passed config

    Arguments:

        frame (np.ndarray):
        config (dict): idtrackerai config

    Returns
        contour_list (list): List of contours. See draw_frame on how to draw them on the frame
    """
    if not HAS_IDTRACKERAI:
        raise RuntimeError("segmentation needs idtrackerai, which is not installed")
    config=process_config(config)
    # assert not isinstance(config["min_area"], str)


    roi_mask = np.zeros_like(frame)
    roi_contour = np.array(eval(config["rois"][0][0])).reshape((-1, 1, 2))
    roi_mask = cv2.drawContours(roi_mask, [roi_contour], -1, 255, -1)
    config["mask"]=roi_mask
    # cv2.imwrite("mask.png", roi_mask)
    config["resolution_reduction"]=1.0

    (
        bounding_boxes,
        miniframes,
        centroids,
        areas,
        pixels,
        contours,
        estimated_body_lengths
    ) = _process_frame(
        frame,
        config,
        0,
        "NONE",
        "NONE",
    )

    contours_list = [contour.tolist() for contour in contours]
    return contours_list



def annotate_text(frame, color, text, org, fontScale=1):

    fontScale = 1
    thickness = 2
    fontFace = cv2.FONT_HERSHEY_SIMPLEX

    textSize = cv2.getTextSize(text, fontFace, fontScale, thickness)[0]

    # Calculate the box in which the text will be placed (x, y, w, h)
    text_box = (org[0], org[1] - textSize[1], textSize[0], textSize[1])

    # Adjust the top-left corner to draw the rectangle
    rect_top_left = (text_box[0], text_box[1] - 5)  # Adjusted for padding
    rect_bottom_right = (text_box[0] + text_box[2], text_box[1] + text_box[3] + 10)  # Adjusted for padding

    # Draw a white rectangle
    cv2.rectangle(frame, rect_top_left, rect_bottom_right, (255, 255, 255), cv2.FILLED)

    # Then, put the text on the image
    frame = cv2.putText(frame, text, org, fontFace, fontScale, color, thickness)

    return frame
    
def annotate_frame(frame, data):
    """
    Annotate why is the frame marked for validation

    Arguments:

        frame (np.array): Original frame from the experiment
        data (dict-like): Contains
                yolov7_qc
                inter_qc
                frame_number
                chunk
    
    Return:

        frame (np.array): The same frame but now has a text banner
        that tells the user why the frame was marked 
    """

    if data["yolov7_qc"]:
        frame=annotate_text(frame, BLACK, "YOLOv7", (10, 50))
    else:
        frame=annotate_text(frame, RED, "YOLOv7", (10, 50))
    
    if data["inter_qc"]:
        frame=annotate_text(frame, BLACK, "Fragments", (10, 100))
    else:
        frame=annotate_text(frame, RED, "Fragments", (10, 100))

    chunk=data["chunk"]
    frame_number=data["frame_number"]
    frame=annotate_text(frame, BLACK, f"{str(chunk).zfill(6)} - {frame_number}", (700, 50), fontScale=.3)
    return frame


def draw_frame(frame, tracking_data, number_of_animals, blobs=None, field="identity"):
    """

    Arguments:

        tracking_data (pd.DataFrame): Contains
            x, y, fragment, and whatever field is set to
    """
    colors=get_spaced_colors(number_of_animals, black=False)

    for i, row in tracking_data.iterrows():
        org=(int(row["x"]), int(row["y"]))
        identity=int(row[field])
        try:
            fragment=int(row["fragment"])
        except ValueError:
            fragment="NaN"

        if identity<=0:
            color=(0, 0, 0)
        else:
            color=colors[identity-1]
    
        frame=cv2.putText(
            frame, text=f"{identity} ({fragment})",
            org=org,
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            thickness=2,
            color=color,
            fontScale=1,
        )
    
    return frame



def filter_by_date(experiment):
    date_time = os.path.basename(experiment)[:10]
    dt = datetime.datetime.strptime(date_time, "%Y-%m-%d")
    return dt >= datetime.datetime.strptime("2023-05-23", "%Y-%m-%d")




DB_RE = re.compile(r".*FlyHostel.*db")
def update_experiments(root=None, output="index.txt"):
    root = Path(root or os.environ["FLYHOSTEL_VIDEOS"])

    entries = []
    # experiment folders (4 levels) and their arenas (FlyHostel<N>/<X>X/<date>/arenas/<n>/)
    for path in [*root.glob("*/*/*/*"), *root.glob("*/*/*/arenas/*/*")]:
        rel = path.relative_to(root).as_posix()
        if path.name == "index.db":            # -not -name index.db
            continue
        if DB_RE.fullmatch(rel) and path.stat().st_size > 0:   # -regex .*FlyHostel.*db -size +0c
            entries.append(f"./{rel}")

    entries.sort()
    (root / output).write_text("\n".join(entries) + "\n")
    return entries

def list_experiments():
    # cd $FLYHOSTEL_VIDEOS
    # experiments.INDEX_COMMAND > index.txt (Overview tab: "Rebuild index")
    # update_experiments
    path=os.path.join(os.environ["FLYHOSTEL_VIDEOS"], "index.txt")
    # an annotator's folder has none until an experiment is downloaded (Drive exchange tab)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return {"experiments": []}
    index=pd.read_csv(path, header=None)
    dbfiles=index[0]
    experiments=[os.path.basename(path).replace(".db", "") for path in dbfiles]
    return {"experiments": experiments}


def generate_database_filename(experiment):
    sqlite_file=os.path.join(
        os.environ["FLYHOSTEL_VIDEOS"], to_relpath(experiment), to_flat(experiment) + ".db"
    )
    return sqlite_file


def load_idtrackerai_config(basedir):
    dbfile = os.path.join(basedir, to_flat(basedir) + ".db")
    with sqlite3.connect(dbfile) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM METADATA WHERE field = 'idtrackerai_conf';")
        config_str = cursor.fetchone()

    idtrackerai_config = json.loads(config_str[0].rstrip('\n'))
    return idtrackerai_config

def load_flyhostel_metadata(basedir_suffix, db_manager):
    metadata_table=db_manager.tables["METADATA"]
    try:
        metadata=load_experiment_metadata(metadata_table, db_manager.dbfile)
    except Exception as error:
        logger.error(error)
        logger.error(traceback.print_exc())
        print(basedir_suffix)
        metadata = (None, None, None)

    return metadata

def load_experiment(basedir_suffix, chunk, db_manager):

    basedir = os.path.join(os.environ["FLYHOSTEL_VIDEOS"], basedir_suffix)
    if not os.path.exists(basedir):
        logger.error(f"{basedir} not found")
        return {"message": f"{basedir} does not exist"}, None, None, None

    # load idtrackerai_config
    idtrackerai_config=load_idtrackerai_config(basedir)

    # load videocapture object
    store_path = os.path.join(basedir, "metadata.yaml")
    logger.debug("Initializing %s - chunk %s", store_path, chunk)
    # a minimal bundle of the Drive exchange (exchange_bundle.py): clips of the scene frames only
    bundle = bundle_info(basedir)
    if bundle is not None:
        cap = LiteVideoCapture(store_path, chunk, exact=True)
    else:
        cap = VideoCapture(store_path, chunk)

    if cap is None:
        logger.error(f"Could not load VideoCapture {store_path}")
        metadata=(None, None, None)
    else:
        try:

            metadata=load_flyhostel_metadata(basedir_suffix, db_manager)
            chunksize=metadata[1]
            if chunksize is None:
                # load_experiment_metadata failed (logged above), most often an ethoscope_metadata without rows:
                # the experiment was analyzed before its flies were entered in the metadata sheets
                raise ValueError(
                    "cannot read the METADATA of the database (an ethoscope_metadata without rows? fill the "
                    "metadata sheet, then update the experiment's metadata from the Overview tab); see the server log"
                )
            frame_number = bundle["first_frame"] if bundle is not None else chunksize * chunk
            frame, (frame_number, frame_timestamp) = cap.get_image(frame_number)
        except Exception as error:
            logger.error(error)
            logger.error("Cannot load %s", basedir_suffix)
            raise error

    return {"message": "success"}, cap , metadata, idtrackerai_config


def has_database(experiment):
    return os.path.exists(generate_database_filename(experiment))


def load_experiment_without_database(basedir_suffix, chunk, reference_hour=None):
    """For experiments not analyzed yet (no .db): the raw recording only.

    Returns cap, (offset, chunksize, framerate), idtrackerai config (None if the
    folder has no <date>.conf), store info {frame_min, frame_max, index_db}.
    offset is None without reference_hour (no ZT then).
    `chunk` is lowered to the last chunk recorded.
    """
    basedir = os.path.join(os.environ["FLYHOSTEL_VIDEOS"], basedir_suffix)
    store_path = os.path.join(basedir, "metadata.yaml")
    if not os.path.exists(store_path):
        raise FileNotFoundError(f"{store_path} not found: not a recording")

    chunks = sorted(
        int(os.path.splitext(os.path.basename(p))[0])
        for p in glob.glob(os.path.join(basedir, "[0-9][0-9][0-9][0-9][0-9][0-9].*"))
        if os.path.splitext(p)[1] in (".mp4", ".avi")
    )
    if not chunks:
        raise FileNotFoundError(f"{basedir} has no video chunks")
    if chunk not in chunks:
        chunk = max([c for c in chunks if c <= chunk] or [chunks[0]])

    # Opening a store without index.db makes imgstore write one (as for every analyzed experiment)
    cap = VideoCapture(store_path, chunk)
    store = cap._cap
    chunksize = int(float(store._metadata["chunksize"]))
    framerate = int(float(store._metadata["framerate"]))

    # frame_time counts from the o'clock hour the recording started in, which is the
    # hour in the folder name (as the date_time of analyzed experiments)
    offset = None
    date_time = os.path.basename(experiment_folder(basedir_suffix))
    match = re.search(r"_(\d{2})-\d{2}-\d{2}$", date_time)
    if match and reference_hour is not None:
        offset = int(match.group(1)) * 3600 - int(float(reference_hour) * 3600)

    idtrackerai_config = None
    conf = os.path.join(basedir, date_time + ".conf")
    if os.path.exists(conf):
        try:
            with open(conf) as handle:
                idtrackerai_config = json.load(handle)
        except Exception as error:
            logger.warning("Cannot read %s: %s", conf, error)

    info = {
        "frame_min": int(store.frame_min),
        "frame_max": int(store.frame_max),
        "index_db": store.index_db_path,
        "chunk": chunk,
    }
    return cap, (offset, chunksize, framerate), idtrackerai_config, info


def frame_time_from_index(index_db, frame_number):
    """frame_time of imgstore's index.db (what STORE_INDEX holds in analyzed experiments)."""
    try:
        with sqlite3.connect(f"file:{index_db}?mode=ro", uri=True, timeout=5) as conn:
            row = conn.execute("SELECT frame_time FROM frames WHERE frame_number = ?", (frame_number,)).fetchone()
        return row[0] if row else None
    except sqlite3.Error as error:
        logger.warning("Cannot read %s: %s", index_db, error)
        return None


def load_experiment_metadata(table, dbfile):
    """(offset, chunksize, framerate): offset = seconds to add to frame_time / 1000 to get the Group viewer's ZT
    (zt_origin.viewer_offset_s: frame_time counts from the folder name's start, flyhostel's get_frame_time_origin;
    until v1.32.0 date_time floored to the hour, 1 h late for recordings created an hour after their folder's start)"""
    out = table.query.filter_by(field="ethoscope_metadata")

    ethoscope_metadata=out.all()[0].value
    ethoscope_metadata=str2pandas(ethoscope_metadata)

    if ethoscope_metadata.shape[0]==0:
        raise Exception("Ethoscope metadata is empty")
    else:
        reference_hour=ethoscope_metadata["reference_hour"].values
        assert np.all(np.diff(reference_hour) == 0)
        reference_hour=reference_hour[0].item()


    offset = zt_origin.viewer_offset_s(dbfile, reference_hour)

    out = table.query.filter_by(field="chunksize")
    chunksize=int(float(out.all()[0].value))

    out = table.query.filter_by(field="framerate")
    framerate=int(float(out.all()[0].value))

    return offset, chunksize, framerate


def str2pandas(string):
    temp_file=tempfile.NamedTemporaryFile(mode="w", suffix=".csv", prefix="fh_viewer_metadata_")

    with open(temp_file.name, "w") as filehandle:
        filehandle.write(string)

    return pd.read_csv(temp_file.name, index_col=0)
