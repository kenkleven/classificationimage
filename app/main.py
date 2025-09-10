from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import uvicorn
from PIL import Image
import io
import torch
import torchvision.transforms as transforms
import gradio as gr
from model import cnn_model, device

app = FastAPI()

# ⚠️ Transformation image corrigée pour 224x224
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # correspond au modèle entraîné
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# Prédiction FastAPI
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)  # (1,3,224,224)
    with torch.no_grad():
        outputs = cnn_model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
    return JSONResponse({"predicted_class": pred_class, "probabilities": probs.cpu().numpy().tolist()})

# Gradio interface
def gradio_predict(img):
    img_tensor = transform(img).unsqueeze(0).to(device)  # (1,3,224,224)
    with torch.no_grad():
        outputs = cnn_model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
    return pred_class

gr_interface = gr.Interface(fn=gradio_predict,
                            inputs=gr.Image(type="pil"),
                            outputs="label",
                            title="Classifier des images de produit d'un centre commercial")

# Run FastAPI + Gradio
@app.on_event("startup")
def startup_event():
    import threading
    threading.Thread(target=lambda: gr_interface.launch(server_name="0.0.0.0", server_port=7860, share=False)).start()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
