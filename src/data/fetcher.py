import yt_dlp
import re
from youtube_transcript_api import YouTubeTranscriptApi

def extract_video_id(url):
    """
    Extracts the video ID from a YouTube URL.
    """
    video_id_match = re.search(r'(?:v=|\/)([0-9A-Za-z_-]{11}).*', url)
    if video_id_match:
        return video_id_match.group(1)
    return None

def get_video_transcript(video_id):
    """
    Fetches the transcript for a video ID. Returns empty string if not found.
    """
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        # Combine all parts into one string
        full_transcript = " ".join([t['text'] for t in transcript_list])
        return full_transcript
    except Exception:
        return "" # Fail silently

def fetch_video_metadata(url):
    """
    Fetches title, description, and tags for a given YouTube URL using yt-dlp.
    Returns a dictionary with metadata or None if failed.
    """
    ydl_opts = {
        'quiet': True,
        'skip_download': True,
        'extract_flat': True,
        'force_generic_extractor': False,
        'no_warnings': True,
        'nocheckcertificate': True,
        'ignoreerrors': True,
        'logtostderr': False,
        'no_call_home': True,
        # Impersonate Android client to avoid 403
        'extractor_args': {'youtube': {'player_client': ['android', 'web']}},
        'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    }
    
    try:
        # Extract ID first for transcript
        video_id = extract_video_id(url)
        transcript = ""
        if video_id:
            transcript = get_video_transcript(video_id)
            
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            
            # Sanitizing fields
            return {
                'id': info.get('id'),
                'title': info.get('title', ''),
                'description': info.get('description', ''),
                'tags': info.get('tags', []),
                'categories': info.get('categories', []),
                'channel': info.get('uploader', ''), 
                'transcript': transcript, # Added Transcript
                'url': info.get('webpage_url', url)
            }
    except Exception as e:
        print(f"Error fetching metadata for {url}: {e}")
        return None

if __name__ == "__main__":
    # Test
    test_url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    print(fetch_video_metadata(test_url))
