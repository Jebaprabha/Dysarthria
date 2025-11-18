import os
import cv2
import numpy as np
import librosa
import matplotlib.pyplot as plt
import tensorflow as tf
import sounddevice as sd
import soundfile as sf
import tkinter as tk
from tkinter import filedialog, messagebox

# =========================
# CONFIGURATION (same as training)
# =========================
class conf:
    sampling_rate = 44100
    duration = 1   # seconds
    hop_length = 350 * duration
    fmin = 1
    fmax = sampling_rate // 2
    n_mels = 256
    n_fft = n_mels * 20
    samples = sampling_rate * duration

IMG_SIZE = 50
DATADIR = "dataset"
CATEGORIES = os.listdir(DATADIR)

# =========================
# Load trained model
# =========================
model = tf.keras.models.load_model("CNN.model")

# =========================
# Audio Processing Functions
# =========================
def read_audio(conf, pathname, trim_long_data=True):
    try:
        y, sr = librosa.load(pathname, sr=conf.sampling_rate)
    except Exception as e:
        messagebox.showerror("Error", f"❌ Could not load {pathname}: {e}")
        return None
    if y is None or len(y) == 0:
        return None
    y, _ = librosa.effects.trim(y)
    if len(y) > conf.samples:
        if trim_long_data:
            y = y[:conf.samples]
    else:
        padding = conf.samples - len(y)
        offset = padding // 2
        y = np.pad(y, (offset, conf.samples - len(y) - offset), 'constant')
    return y

def audio_to_melspectrogram(conf, audio):
    spectrogram = librosa.feature.melspectrogram(
        y=audio,
        sr=conf.sampling_rate,
        n_mels=conf.n_mels,
        hop_length=conf.hop_length,
        n_fft=conf.n_fft,
        fmin=conf.fmin,
        fmax=conf.fmax
    )
    spectrogram = librosa.power_to_db(spectrogram)
    return spectrogram.astype(np.float32)

def audio_file_to_image(pathname):
    x = read_audio(conf, pathname, trim_long_data=True)
    if x is None:
        return None
    mel = audio_to_melspectrogram(conf, x)

    # Save & reload as image (for consistency with training pipeline)
    plt.imshow(mel, interpolation='nearest', aspect='auto', origin='lower')
    plt.axis("off")
    plt.savefig("temp_test.jpg", bbox_inches='tight', pad_inches=0)
    plt.close()

    img_array = cv2.imread("temp_test.jpg", cv2.IMREAD_GRAYSCALE)
    new_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    return new_array

# =========================
# Predict function
# =========================
def predict_audio_file(audio_path):
    img = audio_file_to_image(audio_path)
    if img is None:
        messagebox.showwarning("Warning", "⚠️ Could not process audio file.")
        return

    X = np.array(img).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    X = X / 255.0

    prediction = model.predict(X, verbose=0)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    result = f"🎵 File: {audio_path}\n✅ Predicted: {CATEGORIES[class_index]}\n📊 Confidence: {confidence:.2f}%"
    messagebox.showinfo("Prediction Result", result)

# =========================
# Record audio
# =========================
def record_audio(filename="recorded.wav", duration=2):
    messagebox.showinfo("Recording", f"🎙️ Recording {duration} seconds...")
    recording = sd.rec(int(duration * conf.sampling_rate), samplerate=conf.sampling_rate, channels=1, dtype='float32')
    sd.wait()
    sf.write(filename, recording, conf.sampling_rate)
    return filename

# =========================
# Tkinter GUI
# =========================
def upload_audio():
    file_path = filedialog.askopenfilename(
        title="Select an audio file",
        filetypes=[("Audio Files", "*.wav *.mp3 *.flac")]
    )
    if file_path:
        predict_audio_file(file_path)

def record_and_predict():
    file_path = record_audio(duration=2)  # record 2 seconds
    predict_audio_file(file_path)

def exit_app():
    root.destroy()

# Create Tkinter window
root = tk.Tk()
root.title("🎵 Audio Classifier")
root.geometry("400x250")

label = tk.Label(root, text="Audio Classification using CNN", font=("Arial", 14, "bold"))
label.pack(pady=20)

btn_upload = tk.Button(root, text="📂 Upload Audio File", command=upload_audio, width=25, height=2, bg="lightblue")
btn_upload.pack(pady=10)

btn_record = tk.Button(root, text="🎙️ Record Audio", command=record_and_predict, width=25, height=2, bg="lightgreen")
btn_record.pack(pady=10)

btn_exit = tk.Button(root, text="❌ Exit", command=exit_app, width=25, height=2, bg="salmon")
btn_exit.pack(pady=10)

root.mainloop()
