import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model

# -------------------------------
# Load Model
# -------------------------------
MODEL_PATH = "brain.h5"
IMG_SIZE = 224  # Change if needed

try:
    model = load_model(MODEL_PATH)
except:
    print("Error loading model!")
    exit()

# -------------------------------
# Main Window (Fullscreen)
# -------------------------------
root = tk.Tk()
root.title("Brain Tumor Detection System")
root.state("zoomed")   # Fullscreen (Windows)
root.configure(bg="#f1f5f9")

image_path = None
display_image = None

# -------------------------------
# Functions
# -------------------------------
def load_image():
    global image_path, display_image
    image_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if image_path:
        img = Image.open(image_path).resize((400, 400))
        display_image = ImageTk.PhotoImage(img)
        image_label.config(image=display_image)
        result_label.config(
            text="Image loaded successfully.\nClick PREDICT to continue.",
            fg="#334155"
        )

def preprocess_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict():
    if not image_path:
        messagebox.showwarning("Warning", "Please load an MRI image first!")
        return

    img = preprocess_image(image_path)
    pred = model.predict(img)[0][0]

    if pred > 0.5:
        result_label.config(
            text=f"🧠 BRAIN TUMOR DETECTED\nConfidence: {pred*100:.2f}%",
            fg="#dc2626"
        )
    else:
        result_label.config(
            text=f"✅ NO TUMOR DETECTED\nConfidence: {(1-pred)*100:.2f}%",
            fg="#16a34a"
        )

def reset():
    global image_path, display_image
    image_path = None
    display_image = None
    image_label.config(image="")
    result_label.config(
        text="Load an MRI image to begin analysis.",
        fg="#334155"
    )

def exit_fullscreen(event=None):
    root.destroy()

# -------------------------------
# Layout
# -------------------------------
title_label = tk.Label(
    root,
    text="Brain Tumor Detection Using Deep Learning",
    font=("Segoe UI", 32, "bold"),
    bg="#f1f5f9",
    fg="#0f172a"
)
title_label.pack(pady=30)

main_frame = tk.Frame(root, bg="#f1f5f9")
main_frame.pack(expand=True)

# Image Display
image_frame = tk.Frame(
    main_frame,
    bg="#e2e8f0",
    width=420,
    height=420
)
image_frame.grid(row=0, column=0, padx=80)
image_frame.pack_propagate(False)

image_label = tk.Label(image_frame, bg="#e2e8f0")
image_label.pack(expand=True)

# Right Panel
right_frame = tk.Frame(main_frame, bg="#f1f5f9")
right_frame.grid(row=0, column=1)

result_label = tk.Label(
    right_frame,
    text="Load an MRI image to begin analysis.",
    font=("Segoe UI", 22),
    bg="#f1f5f9",
    fg="#334155",
    justify="center"
)
result_label.pack(pady=40)

button_style = {
    "font": ("Segoe UI", 18, "bold"),
    "width": 18,
    "bd": 0,
    "padx": 10,
    "pady": 12
}

tk.Button(
    right_frame,
    text="Load MRI Image",
    bg="#3b82f6",
    fg="white",
    command=load_image,
    **button_style
).pack(pady=15)

tk.Button(
    right_frame,
    text="Predict Tumor",
    bg="#22c55e",
    fg="white",
    command=predict,
    **button_style
).pack(pady=15)

tk.Button(
    right_frame,
    text="Reset",
    bg="#f97316",
    fg="white",
    command=reset,
    **button_style
).pack(pady=15)

tk.Label(
    root,
    text="Press ESC to exit",
    font=("Segoe UI", 12),
    bg="#f1f5f9",
    fg="#64748b"
).pack(pady=10)

root.bind("<Escape>", exit_fullscreen)

# -------------------------------
# Run App
# -------------------------------
root.mainloop()
