import io
import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torchvision.transforms.functional as TF
import base64


# TO RUN THIS APP:
# cd gmm/lab3
# python app.py

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

class UNetColorizer(nn.Module):
    def __init__(self):
        super(UNetColorizer, self).__init__()
        self.enc1 = self._conv_block(1, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._conv_block(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        
        self.bottleneck = self._conv_block(64, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self._conv_block(128, 64)
        
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = self._conv_block(64, 32)
        
        self.final = nn.Conv2d(32, 3, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def _conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        
        bn = self.bottleneck(p2)
        
        u1 = self.up1(bn)
        cat1 = torch.cat([u1, e2], dim=1)
        d1 = self.dec1(cat1)
        
        u2 = self.up2(d1)
        cat2 = torch.cat([u2, e1], dim=1)
        d2 = self.dec2(cat2)
        
        out = self.final(d2)
        return self.sigmoid(out)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNetColorizer().to(device)

if os.path.exists("colorization_model.pth"):
    model.load_state_dict(torch.load("colorization_model.pth", map_location=device))
    print("Model weights loaded successfully!")
else:
    print("WARNING: colorization_model.pth not found. Model will work with random weights.")

model.eval()

# Input transforms (must match those used during training)
transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(".", "index.html")

@app.route("/colorize", methods=["POST"])
def colorize_image():
    if "file" not in request.files:
        return jsonify({"error": "No file parameter"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        image = Image.open(file.stream).convert('RGB')
        
        # We need the original dimensions to restore the shape properly
        orig_width, orig_height = image.size
        
        # Transform into a [1, 1, 96, 96] tensor
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output_tensor = model(input_tensor) # Output is RGB format: [1, 3, 96, 96]
        
        # Convert the resulting tensor back into a PIL Image and upscale smoothly
        out_image_tensor = output_tensor.squeeze(0).cpu() # [3, 96, 96]
        out_image_pil = TF.to_pil_image(out_image_tensor)
        out_image_pil = out_image_pil.resize((orig_width, orig_height), resample=Image.BICUBIC)

        #  Convert original high-res image to YCbCr (Luminance + Chrominance)
        # We use it to preserve high resolution details
        orig_ycbcr = image.convert('YCbCr')
        y_orig, cb_orig, cr_orig = orig_ycbcr.split() # y_orig = High-res black&white details
        
        # Convert model's colorized output to YCbCr
        colorized_ycbcr = out_image_pil.convert('YCbCr')
        _, cb_color, cr_color = colorized_ycbcr.split() # cb, cr = Upscaled blurry colors
        
        # 3. Merge original high-res Luminance (Y) with model's Chrominance (Cb, Cr)
        final_image = Image.merge('YCbCr', (y_orig, cb_color, cr_color)).convert('RGB')

        # Encode as base64 to present on the frontend
        buffered = io.BytesIO()
        final_image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        img_data_url = f"data:image/jpeg;base64,{img_str}"

        return jsonify({
            "success": True,
            "colorized_image": img_data_url,
            "message": "Image successfully colorized!"
        })

    except Exception as e:
        print("Error during colorization:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("Running application on port 5002...")
    app.run(host="0.0.0.0", port=5002, debug=True)
