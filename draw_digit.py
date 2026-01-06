import tkinter as tk
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

# Trained model load
model = tf.keras.models.load_model("digit_model.h5")

canvas_width = 280
canvas_height = 280

# Tkinter window
root = tk.Tk()
root.title("Draw Digit")

canvas = tk.Canvas(root, width=canvas_width, height=canvas_height, bg="white")
canvas.pack()

image = Image.new("L", (canvas_width, canvas_height), "white")
draw = ImageDraw.Draw(image)

def paint(event):
    x1, y1 = event.x - 12, event.y - 12
    x2, y2 = event.x + 12, event.y + 12
    canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
    draw.ellipse([x1, y1, x2, y2], fill="black")

def predict_digit():
    img = image.resize((28, 28))
    img = np.array(img)

    # MNIST style
    img = 255 - img
    img = img / 255.0

    # Thicker digit effect
    img = img.reshape(1,28,28,1)

    prediction = model.predict(img)
    digit = np.argmax(prediction)

    confidence = np.max(prediction) * 100
    result_label.config(
        text=f"Predicted: {digit} ({confidence:.2f}%)"
    )

def clear_canvas():
    canvas.delete("all")
    draw.rectangle([0,0,canvas_width,canvas_height], fill="white")
    result_label.config(text="Draw a Digit")

canvas.bind("<B1-Motion>", paint)

btn_predict = tk.Button(root, text="Predict", command=predict_digit)
btn_predict.pack()

btn_clear = tk.Button(root, text="Clear", command=clear_canvas)
btn_clear.pack()

result_label = tk.Label(root, text="Draw a Digit", font=("Arial", 16))
result_label.pack()

root.mainloop()
