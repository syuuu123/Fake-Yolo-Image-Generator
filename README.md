# Fake-Yolo-Image-Generator
Gui to generate fake images quickly by pasting images onto a background image and annotate them according using the yolo format

Start it with `python "Fake Image Generator GUI_v2.py"`.

## Create images
1. Open a background photo, or use the webcam or screen.
2. Open a subject with a plain background, and set its size, rotation and brightness.
3. Click the photo where the subject should go. The yellow box is the YOLO label.
   Press **S** to save the .jpg and its .txt label, or **Esc** to discard it.

## Find a filter
See one photo under every filter. Click one to view it large and tune it, then
**Add as a layer** to stack more on top. **Layers** shows the filters in order,
with a before and after for each one. **Save photo and tuning** writes the
full-resolution photo (.png) and the exact values of every filter (.json).

Run the tests with `python -m unittest discover tests`.
