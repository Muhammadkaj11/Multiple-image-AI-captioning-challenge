import os
import requests
from PIL import Image
from transformers import pipeline
import openai
import concurrent.futures
from typing import List, Dict
import json
from datetime import datetime

# Configuration - Set these in your environment or config.py
try:
    from config import HF_API_KEY, OPENAI_API_KEY
except ImportError:
    HF_API_KEY = os.getenv("HF_API_KEY", "")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

class ImageCaptioner:
    """Base class for image captioning services"""
    def __init__(self, name: str):
        self.name = name
    
    def caption_image(self, image_path: str) -> str:
        raise NotImplementedError

class HuggingFaceCaptioner(ImageCaptioner):
    """Hugging Face API captioning service"""
    def __init__(self):
        super().__init__("Hugging Face API")
        self.model_id = "nlpconnect/vit-gpt2-image-captioning"
        self.api_url = f"https://api-inference.huggingface.co/models/{self.model_id}"
        self.headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    
    def caption_image(self, image_path: str) -> str:
        try:
            with open(image_path, "rb") as f:
                data = f.read()
            response = requests.post(self.api_url, headers=self.headers, data=data)
            response.raise_for_status()
            return response.json()[0]['generated_text']
        except Exception as e:
            return f"Error: {str(e)}"

class LocalBLIPCaptioner(ImageCaptioner):
    """Local BLIP model captioning"""
    def __init__(self):
        super().__init__("Local BLIP Model")
        self.model = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
    
    def caption_image(self, image_path: str) -> str:
        try:
            result = self.model(image_path)
            return result[0]['generated_text']
        except Exception as e:
            return f"Error: {str(e)}"

class OpenAIClipCaptioner(ImageCaptioner):
    """OpenAI CLIP captioning"""
    def __init__(self):
        super().__init__("OpenAI CLIP")
        openai.api_key = OPENAI_API_KEY
    
    def caption_image(self, image_path: str) -> str:
        try:
            with open(image_path, "rb") as f:
                response = openai.ChatCompletion.create(
                    model="gpt-4-vision-preview",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Describe this image in detail."},
                                {"type": "image_url", "image_url": f"data:image/jpeg;base64,{f.read().encode('base64')}"},
                            ],
                        }
                    ],
                    max_tokens=300,
                )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error: {str(e)}"

def process_images(folder_path: str, captioners: List[ImageCaptioner]) -> Dict[str, Dict[str, str]]:
    """Process all images in folder with all captioning services"""
    results = {}
    valid_extensions = ('.jpg', '.jpeg', '.png', '.webp')
    
    with concurrent.futures.ThreadPoolExecutor() as executor:
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(valid_extensions):
                image_path = os.path.join(folder_path, filename)
                results[filename] = {}
                
                # Submit all captioning tasks for this image
                future_to_service = {
                    executor.submit(captioner.caption_image, image_path): captioner.name
                    for captioner in captioners
                }
                
                # Collect results as they complete
                for future in concurrent.futures.as_completed(future_to_service):
                    service_name = future_to_service[future]
                    try:
                        results[filename][service_name] = future.result()
                    except Exception as e:
                        results[filename][service_name] = f"Error: {str(e)}"
    
    return results

def save_results(results: Dict, output_file: str):
    """Save results to JSON file with timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    output = {
        "timestamp": timestamp,
        "results": results
    }
    
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to {output_file}")

def main():
    print("Multi-AI Image Captioning Tool")
    print("------------------------------")
    
    # 1. Get folder path
    folder_path = input("Enter path to images folder (press Enter for 'images'): ").strip()
    if not folder_path:
        folder_path = "images"
    
    if not os.path.isdir(folder_path):
        print(f"Error: Folder '{folder_path}' doesn't exist")
        return
    
    # 2. Initialize captioning services
    captioners = []
    if HF_API_KEY:
        captioners.append(HuggingFaceCaptioner())
    captioners.append(LocalBLIPCaptioner())
    if OPENAI_API_KEY:
        captioners.append(OpenAIClipCaptioner())
    
    if not captioners:
        print("Error: No captioning services available (missing API keys?)")
        return
    
    # 3. Process images
    print(f"\nProcessing images in '{folder_path}' with {len(captioners)} services...")
    results = process_images(folder_path, captioners)
    
    # 4. Save results
    output_file = "caption_results.json"
    save_results(results, output_file)
    
    # 5. Show sample output
    print("\nSample output:")
    first_image = next(iter(results))
    for service, caption in results[first_image].items():
        print(f"\n{service}:")
        print(caption[:200] + "..." if len(caption) > 200 else caption)

if __name__ == "__main__":
    main()