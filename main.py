import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, APIRouter
import uvicorn
import io
from torchvision import transforms
import torch.nn as nn
from PIL import Image
from pydantic import BaseModel
import streamlit as st

loaded_classes = torch.load('classesrgbgray (1).pt')

transform_gray = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(),
    transforms.ToTensor(),
])

transform_rgb = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
class ImageAlexneGray(nn.Module):
  def __init__(self):
     super().__init__()
     self.first = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(2),
      )
     self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(256 * 14 * 14, 512), # Corrected input size
        nn.ReLU(),
        nn.Linear(512, 5)
     )

  def forward(self, image):
    image = self.first(image)
    image = self.second(image)
    return image
class ImageAlexnetRGB(nn.Module):
  def __init__(self):
     super().__init__()
     self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(2),
      )
     self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(256 * 14 * 14, 512), # Corrected input size
        nn.ReLU(),
        nn.Linear(512, 5)
     )

  def forward(self, image):
    image = self.first(image)
    image = self.second(image)
    return image


check_image_app = FastAPI()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_gray = ImageAlexneGray()
model_rgb = ImageAlexnetRGB()
model_gray.load_state_dict(torch.load('model_gray (2).pth', map_location=device))
model_gray.to(device)
model_gray.eval()
model_rgb.load_state_dict(torch.load('model_rgb (2).pth', map_location=device))
model_rgb.to(device)
model_rgb.eval()


st.title('MY_PROJECT_GRAY CLASSIFIER MODEL')
st.text('Загрузить изображение с цифрой, и модель попробует ее распознать')

model_gray_image = st.file_uploader('Выберите изображение', type=['png', 'jpg', 'jpeg', 'svg'], key='file_uploader_gray')

if not model_gray_image:
    st.info('Загрузите изображение')
else:
    st.image(model_gray_image, caption='Загруженное изображение')

if st.button('Определите цифру', key='predict_digit_1'):
    try:
        image_data = model_gray_image.read()

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform_gray(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model_gray(img_tensor)
            pred = y_pred.argmax(dim=1).item()
        st.success( f'Модель думает, что это цифрa: {loaded_classes[pred]}' )

    except Exception as e:
        st.exception( f'Error {str( e )}' )


st.title('MY_PROJECT_RGB CLASSIFIER MODEL')
st.text('Загрузить изображение с цифрой, и модель попробует ее распознать')

model_rgb_image = st.file_uploader('Выберите изображение', type=['png', 'jpg', 'jpeg', 'svg'], key='file_uploader_rgb')

if not model_rgb_image:
    st.info('Загрузите изображение')
else:
    st.image(model_rgb_image, caption='Загруженное изображение')

if st.button('Определите цифру', key='predict_digit_2'):
    try:
        image_data = model_rgb_image.read()
        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform_rgb(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model_rgb(img_tensor)
            pred2 = y_pred.argmax(dim=1).item()
        st.success( f'Модель думает, что это цифрa: {loaded_classes[pred2]}' )

    except Exception as e:
        st.exception( f'Error {str( e )}' )