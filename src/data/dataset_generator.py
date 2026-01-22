import yt_dlp
import pandas as pd
import os
import time

GENRES = {
    'Education': ['physics explanation', 'math tutorial', 'history documentary', 'Veritasium', 'Khan Academy', 'TED-Ed', 'CrashCourse', 'StudyIQ IAS'],
    'Tech & Coding': ['python programming', 'web development', 'CodeWithHarry', 'Traversy Media', 'Linus Tech Tips', 'system design', 'Marques Brownlee'],
    'Self-Improvement': ['productivity tips', 'morning routine', 'Ali Abdaal', 'Jay Shetty', 'meditation guide', 'study hacks', 'Warikoo'],
    'Gaming': ['minecraft gameplay', 'Techno Gamerz', 'Total Gaming', 'PewDiePie', 'IGN', 'elden ring walkthrough', 'MortaL', 'FC 25', 'FC Mobile', 'GTA 5', 'BGMI', 'PUBG', 'Valorant', 'Free Fire'],
    'Entertainment': ['home tour','stand up comedy', 'BB Ki Vines', 'CarryMinati', 'MrBeast', 'Ashish Chanchlani', 'prank video', 'Dude Perfect'],
    'Travel & Food': ['travel vlog', 'street food', 'vlog', 'food review', 'tourism', 'best places to visit', 'Mark Wiens', 'Traveller', 'Scenic views', 'Drew Binsky', 'tour'],
    'Movies & TV': ['movie trailer', 'Netflix India', 'T-Series', 'Goldmines', 'movie review', 'Dharma Productions', 'YRF', 'Christopher Nolan', 'Batman', 'Superman', 'Marvel Cinematic Universe', 'Avengers', 'Justice League'],
    'Music': ['latest music video', 'T-Series', 'Sony Music India', 'Zee Music Company', 'lofi hip hop', 'Taylor Swift'],
    'News & Politics': ['daily news', 'NDTV', 'Aaj Tak', 'BBC News', 'CNN', 'Dhruv Rathee', 'world news', 'Lallantop'],
    'Sports': ['football highlights', 'Star Sports', 'ICC', 'NBA', 'cricket match', 'Lionel Messi', 'Virat Kohli', 'Ronaldo']
}

VIDEOS_PER_QUERY = 60

def fetch_videos_for_genre(genre, queries):
    videos = []
    ydl_opts = {
        'quiet': True,
        'skip_download': True,
        'extract_flat': True,
        'no_warnings': True,
    }
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for query in queries:
            print(f"Searching for {genre} - {query}...")
            try:
                # ytsearchN:query fetches N results
                search_query = f"ytsearch{VIDEOS_PER_QUERY}:{query}"
                info = ydl.extract_info(search_query, download=False)
                
                if 'entries' in info:
                    for entry in info['entries']:
                        videos.append({
                            'id': entry.get('id'),
                            'title': entry.get('title'),
                            'description': entry.get('description', ''), 
                            'tags': entry.get('tags', []),
                            'channel': entry.get('uploader', ''), # Capture Channel Name
                            'genre': genre
                        })
            except Exception as e:
                print(f"Error searching for {query}: {e}")
            
    return videos

def generate_dataset(output_file='src/data/dataset.csv'):
    all_data = []
    for genre, queries in GENRES.items():
        print(f"Fetching data for genre: {genre}")
        all_data.extend(fetch_videos_for_genre(genre, queries))
    
    df = pd.DataFrame(all_data)
    # Filter out duplicates
    df.drop_duplicates(subset=['id'], inplace=True)
    # Save
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"Dataset saved to {output_file} with {len(df)} samples.")

if __name__ == "__main__":
    generate_dataset()
