import os
from predict import predict

print("Testing Banana Disease Inference API...\n")

# Path to the dataset to grab a few sample images
dataset_test_path = r"c:\Users\BINIL P\OneDrive\Desktop\major2\dataset\test"

# Let's test a couple of images directly from your test dataset
test_images = [
    os.path.join(dataset_test_path, "banana_healthy_leaf", "0.jpg"),
    os.path.join(dataset_test_path, "yellow_sigatoka", "0.jpg"),
]

for img_path in test_images:
    print(f"Testing Image: {img_path}")
    
    # Check if the file exists before testing
    if not os.path.exists(img_path):
        print(f"-> Error: Image file not found at {img_path}")
        print("-" * 40)
        continue
        
    # Call the predict function we wrote
    result = predict(img_path, model_type="vgg16")
    
    if result["success"]:
        print(f"-> Predicted Disease: {result['class_name']}")
        print(f"-> Confidence Score:  {result['confidence']:.2%}")
        print("-> Output JSON structure from predict.py:")
        print("   {")
        print(f"     'class_id': '{result['class_id']}',")
        print(f"     'class_name': '{result['class_name']}',")
        print(f"     'confidence': {result['confidence']:.4f}")
        print("   }\n")
    else:
        print(f"-> Prediction Failed: {result.get('error')}")
        
    print("-" * 40)

print("\nYou can use the exact `predict(img_path)` call in your web server API!")
