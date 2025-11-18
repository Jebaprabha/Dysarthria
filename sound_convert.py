# ------------------------------
# 🎵 Audio to Image Conversion Code
# ------------------------------

# Libraries
import os        # for working with files & folders
import gc        # garbage collection (free memory after each file)
import librosa   # audio processing library
import numpy as np  # number arrays & math
import matplotlib.pyplot as plt  # for plotting and saving images

# ------------------------------
# Function: Create folders for dataset
# ------------------------------
def create_data_folders(categories, base_dir="dataset"):
    # If main dataset folder doesn't exist, create it
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    # Create one subfolder for each category (e.g., "normal", "dysarthria")
    for category in categories:
        category_path = os.path.join(base_dir, category)
        if not os.path.exists(category_path):
            os.makedirs(category_path)

# ------------------------------
# Paths & Categories
# ------------------------------
DATADIR = "data"       # input folder: contains raw audio files
DATADIR1 = "dataset"   # output folder: will store spectrogram images
CATEGORIES = [class_name for class_name in os.listdir(DATADIR)]
# Example: ["normal", "dysarthria"]

# Create dataset folders based on categories
create_data_folders(CATEGORIES, DATADIR1)

# ------------------------------
# Configuration for audio processing
# ------------------------------
class conf:
    sampling_rate = 44100       # how many samples per second 
    duration = 1                # process clips of 1 second
    hop_length = 350 * duration # step size for spectrogram calculation
    fmin = 1                    # min frequency
    fmax = sampling_rate // 2   # max frequency (Nyquist limit)
    n_mels = 256                # resolution of spectrogram (number of frequency bins)
    n_fft = n_mels * 20         # window size for Fourier Transform
    samples = sampling_rate * duration  # total samples per clip (44100 * 1 sec)

# ------------------------------
# Function: Read and clean audio
# ------------------------------
def read_audio(conf, pathname, trim_long_data):
    try:
        # Load audio file with fixed sampling rate
        y, sr = librosa.load(pathname, sr=conf.sampling_rate)
    except Exception as e:
        print(f"❌ Could not load {pathname}: {e}")
        return None

    # If audio is empty, skip
    if y is None or len(y) == 0:
        return None

    # Remove silence from beginning & end
    y, _ = librosa.effects.trim(y)

    # Ensure audio length = exactly 1 second
    if len(y) > conf.samples:        # if longer, cut it
        if trim_long_data:
            y = y[:conf.samples]
    else:                            # if shorter, pad with zeros
        padding = conf.samples - len(y)
        offset = padding // 2
        y = np.pad(y, (offset, conf.samples - len(y) - offset), 'constant')
    return y

# ------------------------------
# Function: Convert audio to Mel-Spectrogram
# ------------------------------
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
    # Convert power values to decibel scale (easier to visualize)
    spectrogram = librosa.power_to_db(spectrogram)
    return spectrogram.astype(np.float32)

# ------------------------------
# Function: Read audio & convert to spectrogram
# ------------------------------
def read_as_melspectrogram(conf, pathname, trim_long_data):
    x = read_audio(conf, pathname, trim_long_data)
    if x is None:
        return None
    return audio_to_melspectrogram(conf, x)

# ------------------------------
# Main Loop: Process all audio files
# ------------------------------
lp = 0  # counter for naming files
for category in CATEGORIES:   # Loop through each category folder
    path = os.path.join(DATADIR, category)   # raw audio path
    path1 = os.path.join(DATADIR1, category) # output image path

    for i, fn in enumerate(os.listdir(path)):   # loop through each file
        pathi = os.path.join(path, fn)
        print(f"Processing {i}: {fn}")

        # Convert audio to mel-spectrogram
        x = read_as_melspectrogram(conf, pathi, trim_long_data=False)
        if x is None:
            print(f"⚠️ Skipping {fn}")
            continue

        lp += 1
        filename = str(lp)  # sequential filename

        # Save spectrogram image (two copies as in code)
        plt.imshow(x, interpolation='nearest', aspect='auto', origin='lower')
        for ju in range(2):
            plt.savefig(os.path.join(path1, f"{ju}_{filename}.jpg"))
        plt.close()

        # Free up memory
        del x
        gc.collect()

print("✅ Processing complete!")
