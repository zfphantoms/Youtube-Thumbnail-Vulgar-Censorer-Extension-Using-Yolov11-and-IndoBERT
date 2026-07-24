"""
Test script untuk YouTube Content Censorer Backend API
Jalankan ini untuk test endpoints manual
"""

import requests
import base64
from pathlib import Path
from PIL import Image
import io

API_BASE = "http://localhost:5000"

def test_health():
    """Test health endpoint"""
    print("\n=== Testing /health ===")
    try:
        response = requests.get(f"{API_BASE}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")

def image_to_base64(image_path):
    """Convert image file to base64"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

def test_classify_image(image_path):
    """Test image classification"""
    print(f"\n=== Testing /classify-image ===")
    print(f"Image: {image_path}")
    
    try:
        if not Path(image_path).exists():
            print(f"Error: Image file not found: {image_path}")
            return
        
        base64_img = image_to_base64(image_path)
        response = requests.post(
            f"{API_BASE}/classify-image",
            json={"image": base64_img},
            timeout=30
        )
        print(f"Status: {response.status_code}")
        result = response.json()
        print(f"Result: {result}")
        
        if result.get("label"):
            print(f"  → Label: {result['label']}")
            print(f"  → Confidence: {result['confidence']:.4f}")
    except Exception as e:
        print(f"Error: {e}")

def test_classify_text(text):
    """Test text classification"""
    print(f"\n=== Testing /classify-text ===")
    print(f"Text: {text}")
    
    try:
        response = requests.post(
            f"{API_BASE}/classify-text",
            json={"text": text},
            timeout=30
        )
        print(f"Status: {response.status_code}")
        result = response.json()
        print(f"Result: {result}")
        
        if result.get("label"):
            print(f"  → Label: {result['label']}")
            print(f"  → Confidence: {result['confidence']:.4f}")
    except Exception as e:
        print(f"Error: {e}")

def test_classify_both(image_path, text):
    """Test combined classification"""
    print(f"\n=== Testing /classify (both) ===")
    print(f"Image: {image_path}")
    print(f"Text: {text}")
    
    try:
        if not Path(image_path).exists():
            print(f"Error: Image file not found: {image_path}")
            return
        
        base64_img = image_to_base64(image_path)
        response = requests.post(
            f"{API_BASE}/classify",
            json={
                "image": base64_img,
                "text": text
            },
            timeout=30
        )
        print(f"Status: {response.status_code}")
        result = response.json()
        print(f"Result:")
        print(f"  Image: {result['image']}")
        print(f"  Text: {result['text']}")
        print(f"  Is Vulgar: {result['is_vulgar']}")
        print(f"  Reason: {result['reason']}")
    except Exception as e:
        print(f"Error: {e}")

def main():
    print("=" * 60)
    print("YouTube Content Censorer - API Test Script")
    print("=" * 60)
    
    # Test health
    test_health()
    
    # Test text classification dengan berbagai contoh
    print("\n\n=== Text Classification Tests ===")
    
    test_texts = [
        "Tutorial cara memerbaiki laptop",
        "Bocil mesum pamer kemesraan berlebih",
        "Video mendidik tentang teknologi AI",
        "Cewek bohay pamer lekuk tubuh sensual",
        "Buka baju no sensor",
    ]
    
    for text in test_texts:
        test_classify_text(text)
        print("-" * 40)
    
    # Test image classification
    print("\n\n=== Image Classification Tests ===")
    
    # Coba cari image di workspace
    test_images = [
        "d:/SKRIPSI ORANG/Adam 22/data thumbnail youtube/GAMBAR REAL VULGAR/1.png",
        "d:/SKRIPSI ORANG/Adam 22/data thumbnail youtube/GAMBAR REAL VULGAR/kaki laki laki.png",
    ]
    
    for img_path in test_images:
        if Path(img_path).exists():
            test_classify_image(img_path)
            print("-" * 40)
    
    print("\n" + "=" * 60)
    print("Test selesai!")
    print("=" * 60)

if __name__ == "__main__":
    main()
