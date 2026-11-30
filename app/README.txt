EdgePlantX app - how to run (Windows)

1. Put this whole folder at:  C:\Data clinic1\Data\EdgePlantX\app
   (the models must be at   C:\Data clinic1\Data\EdgePlantX\models\mobilenetv3_small_best.pth and unet_severity_best.pth)

2. Open Anaconda Prompt and go to the folder:
       cd /d "C:\Data clinic1\Data\EdgePlantX\app"

3. One-time install:
       pip install flask onnxruntime pillow numpy

4. One-time model setup (needs PyTorch, which you already have; takes about a minute):
       python export_app_models.py
   It must end with:  Grad-CAM weights, numpy vs PyTorch autograd: correlation 1.000000

5. Start the app:
       python app.py
   Open  http://127.0.0.1:5000  in a browser, choose a leaf photo, press "Check leaf".

6. To open it from a phone on the same Wi-Fi:
       python app.py --host 0.0.0.0
   then on the phone open  http://<your-computer-IP>:5000  (find the IP with:  ipconfig ).
   The first time, Windows may ask to allow Python through the firewall: allow "Private networks".

After step 4 the app needs only: flask, onnxruntime, pillow, numpy (no PyTorch, no internet).
