import pandas as pd
import google.generativeai as genai
import time
import os
from tqdm import tqdm

# Configuration
INPUT_FILE = 'src/data/dataset.csv'
OUTPUT_FILE = 'src/data/dataset_cleaned.csv'

GENRES = [
    'Education', 'Tech & Coding', 'Self-Improvement', 
    'Gaming', 'Entertainment', 'Travel & Food',
    'Movies & TV', 'Music', 'News & Politics', 'Sports'
]

def clean_dataset(api_key):
    print(f"Loading dataset from {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print(f"Error: File {INPUT_FILE} not found.")
        return

    print("Configuring Gemini API...")
    genai.configure(api_key=api_key)
    
    # List available models to find a working one
    print("Checking available models...")
    available_models = []
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                available_models.append(m.name)
    except Exception as e:
        print(f"Error listing models: {e}")

    # Prioritize 1.5 Flash, then Pro, then others
    model_name = None
    priority_list = [
        'models/gemini-1.5-flash', 
        'models/gemini-1.5-flash-001',
        'models/gemini-1.5-pro',
        'models/gemini-pro',
        'models/gemini-1.0-pro'
    ]
    
    for p in priority_list:
        if p in available_models:
            model_name = p
            break
            
    if not model_name and available_models:
        model_name = available_models[0] # Fallback to first available
        
    if not model_name:
        print("CRITICAL ERROR: No suitable Gemini models found for your API Key.")
        print("Available models:", available_models)
        print("Please check your API Key permissions.")
        return

    print(f"Using Model: {model_name}")
    model = genai.GenerativeModel(model_name)

    # RESUME LOGIC
    start_index = 0
    if os.path.exists(OUTPUT_FILE):
        print(f"Found existing cleaned file: {OUTPUT_FILE}. Resuming...")
        df_cleaned = pd.read_csv(OUTPUT_FILE)
        start_index = len(df_cleaned)
        # We need to maintain the original dataframe structure for appending
        if len(df_cleaned) < len(df):
             print(f"Resuming from row {start_index}...")
        else:
             print("Dataset appears fully cleaned already.")
             return
    else:
        # Initialize output file with header if it doesn't exist
        df.head(0).to_csv(OUTPUT_FILE, index=False)
        
    print(f"Starting cleaning process for {len(df) - start_index} records...")
    
    corrections = 0
    valid_rows_buffer = []
    BUFFER_SIZE = 5 # Save every 5 rows to avoid data loss
    
    # Iterate specifically from start_index
    for index in tqdm(range(start_index, len(df))):
        row = df.iloc[index]
        title = row['title']
        current_genre = row['genre']
        channel = row.get('channel', '')
        
        prompt = f"""
        Act as a YouTube Video Classifier.
        Video Title: "{title}"
        Channel: "{channel}"
        Current Label: "{current_genre}"
        
        Allowed Categories: {', '.join(GENRES)}
        
        Task:
        1. Is the Current Label correct? (Yes/No)
        2. If No, what is the best category from the Allowed Categories list?
        
        Output Format:
        Correct: [Yes/No]
        New Category: [Category Name]
        """
        
        retries = 0
        max_retries = 5
        success = False
        
        while not success and retries < max_retries:
            try:
                response = model.generate_content(prompt)
                text = response.text.strip()
                
                # Parse response
                lines = text.split('\n')
                is_correct = "Yes" in lines[0]
                new_cat = current_genre # Default to keep existing
                
                if not is_correct:
                    for line in lines:
                        if "New Category:" in line:
                            extracted = line.split("New Category:")[1].strip()
                            if extracted in GENRES:
                                new_cat = extracted
                                corrections += 1
                                # print(f"Corrected: {current_genre} -> {new_cat}")
                
                # Update the row with potentially new genre
                row['genre'] = new_cat
                valid_rows_buffer.append(row)
                success = True
                
                time.sleep(4) # Conservative rate limit (15 RPM)
                
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "quota" in error_str.lower():
                    wait_time = 60 * (retries + 1)
                    print(f"\nRate Limit Hit. Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                    retries += 1
                else:
                    print(f"\nError on row {index}: {e}. Skipping row...")
                    # Even if error, we append original row to not lose data
                    valid_rows_buffer.append(row) 
                    success = True
        
        # Save buffer to file periodically
        if len(valid_rows_buffer) >= BUFFER_SIZE:
             pd.DataFrame(valid_rows_buffer).to_csv(OUTPUT_FILE, mode='a', header=False, index=False)
             valid_rows_buffer = []

    # Save remaining
    if valid_rows_buffer:
        pd.DataFrame(valid_rows_buffer).to_csv(OUTPUT_FILE, mode='a', header=False, index=False)
            
    print(f"Cleaning complete. Total corrections this session: {corrections}")

if __name__ == "__main__":
    print("--- YouTube Dataset Cleaner (Teacher-Student) ---")
    key = input("Enter your Gemini API Key: ").strip()
    if key:
        clean_dataset(key)
    else:
        print("API Key required to proceed.")
