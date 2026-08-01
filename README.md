# YOLOv8 Object Detection

Detects objects in an uploaded image using the pretrained **YOLOv8n** model
from Ultralytics, then displays the annotated image and prints each
detected object with its confidence score.

## How it works

1. Installs the `ultralytics` package.
2. Uploads an image (via Colab's file picker).
3. Loads the pretrained `yolov8n.pt` model.
4. Runs inference with a confidence threshold of `0.25` and saves the
   annotated output image.
5. Displays the annotated image inline.
6. Prints each detected object's class name and confidence score.

## Usage (Google Colab — recommended)

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `object_detection.py` or paste its contents into cells.
3. Run the cells in order.
4. When prompted, upload an image file (e.g. `sample.jpg`).

## Usage (Local)

```bash
pip install -r requirements.txt
```

Place an image named `sample.jpg` in this folder (or edit the
`image_path` variable in `object_detection.py`), then run:

```bash
python object_detection.py
```

Note: the `google.colab` import is optional and guarded, so the script
also runs outside Colab, but `IPython.display.Image` will just save a
handle rather than render inline unless you're in a notebook.

## Output

- Annotated image saved to `runs/detect/predict/<filename>`
- Console output listing each detected object and its confidence,
  e.g.:
  ```
  Detected Objects:
  person : 0.91
  dog : 0.78
  ```

## Requirements

See `requirements.txt`.
