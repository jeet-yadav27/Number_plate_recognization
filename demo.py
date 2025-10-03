# Required libraries
import Core.utils as utils
from Core.config import cfg
from Core.yolov4 import YOLOv4, decode

from absl import app, flags
from absl.flags import FLAGS
import cv2
import numpy as np
import time
import os

import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_virtual_device_configuration(
            gpus[0],
            [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=2048)]
        )
    except RuntimeError as e:
        print("GPU memory config error:", e)

import keras_ocr
pipeline = keras_ocr.pipeline.Pipeline()

tf.keras.backend.clear_session()

STRIDES = np.array(cfg.YOLO.STRIDES)
ANCHORS = utils.get_anchors(cfg.YOLO.ANCHORS, False)
NUM_CLASS = len(utils.read_class_names(cfg.YOLO.CLASSES))
XYSCALE = cfg.YOLO.XYSCALE

flags.DEFINE_string('input', 'inputs/1.jpg', 'path to input image')
flags.DEFINE_string('output', 'results/output.jpg', 'path to save results')
flags.DEFINE_integer('size', 608, 'resize images to')

def platePattern(string):
    """Validates Indian license plate format"""
    return (
        9 <= len(string) <= 10 and
        string[:2].isalpha() and
        string[2].isdigit() and
        string[-6:-4].isalpha() and
        string[-4:].isdigit()
    )

def drawText(img, plates):
    """Draws recognized plate numbers on top-left corner"""
    string = 'plates detected :- ' + ', '.join(plates)
    font_scale = 2
    font = cv2.FONT_HERSHEY_PLAIN
    (text_width, text_height) = cv2.getTextSize(string, font, fontScale=font_scale, thickness=1)[0]
    box_coords = ((1, 30), (10 + text_width, 20 - text_height))
    cv2.rectangle(img, box_coords[0], box_coords[1], (255, 255, 255), cv2.FILLED)
    cv2.putText(img, string, (5, 25), font, fontScale=font_scale, color=(0, 0, 0), thickness=2)

def plateDetect(frame, input_size, model):
    """Runs YOLOv4 detection on input frame"""
    frame_size = frame.shape[:2]
    image_data = utils.image_preprocess(np.copy(frame), [input_size, input_size])
    image_data = image_data[np.newaxis, ...].astype(np.float32)
    pred_bbox = model.predict(image_data)
    pred_bbox = utils.postprocess_bbbox(pred_bbox, ANCHORS, STRIDES, XYSCALE)
    bboxes = utils.postprocess_boxes(pred_bbox, frame_size, input_size, 0.25)
    bboxes = utils.nms(bboxes, 0.213, method='nms')
    return bboxes

def main(_argv):
    # Clear previous plate log
    os.makedirs("results", exist_ok=True)
    open("results/plates_detected.txt", "w").close()

    input_layer = tf.keras.layers.Input([FLAGS.size, FLAGS.size, 3])
    feature_maps = YOLOv4(input_layer, NUM_CLASS)
    bbox_tensors = [decode(fm, NUM_CLASS, i) for i, fm in enumerate(feature_maps)]
    model = tf.keras.Model(input_layer, bbox_tensors)
    utils.load_weights(model, 'data/YOLOv4-obj_1000.weights')

    img = cv2.imread(FLAGS.input)
    if img is None:
        print("Error: Could not read input image.")
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    bboxes = plateDetect(img, FLAGS.size, model)
    plates = []

    for bbox in bboxes:
        x1, y1, x2, y2 = map(int, bbox[:4])
        plate_img = img[y1:y2, x1:x2]
        prediction_groups = pipeline.recognize([plate_img])
        string = ''.join([char[0].upper() for char in prediction_groups[0]])

        if platePattern(string) and string not in plates:
            plates.append(string)
            with open("results/plates_detected.txt", "a") as f:
                f.write(string + "\n")

    if plates:
        drawText(img, plates)

    img = utils.draw_bbox(img, bboxes)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(FLAGS.output, img)
    print('Output saved to:', FLAGS.output)
    print('Detected plates saved to: results/plates_detected.txt')

    cv2.imshow("result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        app.run(main)
    except SystemExit:
        pass# Required libraries
import Core.utils as utils
from Core.config import cfg
from Core.yolov4 import YOLOv4, decode

from absl import app, flags
from absl.flags import FLAGS
import cv2
import numpy as np
import time
import os

import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_virtual_device_configuration(
            gpus[0],
            [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=2048)]
        )
    except RuntimeError as e:
        print("GPU memory config error:", e)

import keras_ocr
pipeline = keras_ocr.pipeline.Pipeline()

tf.keras.backend.clear_session()

STRIDES = np.array(cfg.YOLO.STRIDES)
ANCHORS = utils.get_anchors(cfg.YOLO.ANCHORS, False)
NUM_CLASS = len(utils.read_class_names(cfg.YOLO.CLASSES))
XYSCALE = cfg.YOLO.XYSCALE

flags.DEFINE_string('input', 'inputs/1.jpg', 'path to input image')
flags.DEFINE_string('output', 'results/output.jpg', 'path to save results')
flags.DEFINE_integer('size', 608, 'resize images to')

def platePattern(string):
    """Validates Indian license plate format"""
    return (
        9 <= len(string) <= 10 and
        string[:2].isalpha() and
        string[2].isdigit() and
        string[-6:-4].isalpha() and
        string[-4:].isdigit()
    )

def drawText(img, plates):
    """Draws recognized plate numbers on top-left corner"""
    string = 'plates detected :- ' + ', '.join(plates)
    font_scale = 2
    font = cv2.FONT_HERSHEY_PLAIN
    (text_width, text_height) = cv2.getTextSize(string, font, fontScale=font_scale, thickness=1)[0]
    box_coords = ((1, 30), (10 + text_width, 20 - text_height))
    cv2.rectangle(img, box_coords[0], box_coords[1], (255, 255, 255), cv2.FILLED)
    cv2.putText(img, string, (5, 25), font, fontScale=font_scale, color=(0, 0, 0), thickness=2)

def plateDetect(frame, input_size, model):
    """Runs YOLOv4 detection on input frame"""
    frame_size = frame.shape[:2]
    image_data = utils.image_preprocess(np.copy(frame), [input_size, input_size])
    image_data = image_data[np.newaxis, ...].astype(np.float32)
    pred_bbox = model.predict(image_data)
    pred_bbox = utils.postprocess_bbbox(pred_bbox, ANCHORS, STRIDES, XYSCALE)
    bboxes = utils.postprocess_boxes(pred_bbox, frame_size, input_size, 0.25)
    bboxes = utils.nms(bboxes, 0.213, method='nms')
    return bboxes

def main(_argv):
    # Clear previous plate log
    os.makedirs("results", exist_ok=True)
    open("results/plates_detected.txt", "w").close()

    input_layer = tf.keras.layers.Input([FLAGS.size, FLAGS.size, 3])
    feature_maps = YOLOv4(input_layer, NUM_CLASS)
    bbox_tensors = [decode(fm, NUM_CLASS, i) for i, fm in enumerate(feature_maps)]
    model = tf.keras.Model(input_layer, bbox_tensors)
    utils.load_weights(model, 'data/YOLOv4-obj_1000.weights')

    img = cv2.imread(FLAGS.input)
    if img is None:
        print("Error: Could not read input image.")
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    bboxes = plateDetect(img, FLAGS.size, model)
    plates = []

    for bbox in bboxes:
        x1, y1, x2, y2 = map(int, bbox[:4])
        plate_img = img[y1:y2, x1:x2]
        prediction_groups = pipeline.recognize([plate_img])
        string = ''.join([char[0].upper() for char in prediction_groups[0]])

        if platePattern(string) and string not in plates:
            plates.append(string)
            with open("results/plates_detected.txt", "a") as f:
                f.write(string + "\n")

    if plates:
        drawText(img, plates)

    img = utils.draw_bbox(img, bboxes)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(FLAGS.output, img)
    print('Output saved to:', FLAGS.output)
    print('Detected plates saved to: results/plates_detected.txt')

    cv2.imshow("result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        app.run(main)
    except SystemExit:
        pass