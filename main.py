import requests, io
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import uniform_filter, median_filter, gaussian_filter

headers = {"User-Agent": "Mozilla/5.0"}

url1 = "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=600"
url2 = "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=600"

def load_image(url):
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    return np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))

def uniform_noise(img):
    noise = np.random.uniform(-50, 50, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)

def impulse_noise(img, amount=0.05):
    noisy = img.copy().astype(np.float64)
    mask = np.random.random(img.shape[:2]) < amount
    for c in range(3):
        noisy[mask, c] = np.random.choice([0, 255], size=np.sum(mask))
    return noisy.astype(np.uint8)

def mean_filter(img):
    result = np.zeros_like(img)
    for c in range(3):
        result[:,:,c] = uniform_filter(img[:,:,c].astype(np.float64), size=3)
    return result.astype(np.uint8)

def median_filter_rgb(img):
    result = np.zeros_like(img)
    for c in range(3):
        result[:,:,c] = median_filter(img[:,:,c], size=3)
    return result

def gaussian_filter_rgb(img):
    result = np.zeros_like(img)
    for c in range(3):
        result[:,:,c] = gaussian_filter(img[:,:,c].astype(np.float64), sigma=1)
    return result.astype(np.uint8)

def show(original, noisy, title):
    mean   = mean_filter(noisy)
    median = median_filter_rgb(noisy)
    gauss  = gaussian_filter_rgb(noisy)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(title, fontsize=13)

    for ax, img, label in zip(axes,
        [original, noisy, mean, median, gauss],
        ["Oriģināls", "Trokšņains", "Vidējais", "Mediānas", "Gausa"]):
        ax.imshow(img)
        ax.set_title(label)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(title.replace(" ", "_") + ".png", dpi=120)
    plt.show()

img1 = load_image(url1)
img2 = load_image(url2)

show(img1, uniform_noise(img1), "Attels1 Vienmerigas troksnis")
show(img1, impulse_noise(img1), "Attels1 Impulsa troksnis")
show(img2, uniform_noise(img2), "Attels2 Vienmerigas troksnis")
show(img2, impulse_noise(img2), "Attels2 Impulsa troksnis")