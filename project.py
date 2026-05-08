# Step 1: Import Libraries
import pandas as pd
import numpy as np
import re
import nltk
import warnings
warnings.filterwarnings('ignore')
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import pyttsx3
import speech_recognition as sr
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# Step 2: Create Dataset
data = {
 'title': ['Inception','Interstellar','The Dark Knight','Avatar',
 'The Matrix','Avengers Endgame','Pulp Fiction',
 'Forrest Gump','The Godfather','Toy Story',
 'Finding Nemo','The Lion King','Titanic','Gladiator',
 'Braveheart','The Shawshank Redemption','Jurassic Park',
 'Spider-Man','Iron Man','Doctor Strange','Black Panther',
 'Thor Ragnarok','Guardians of the Galaxy',
 'Captain America','Schindler List'],
 'genres': ['Sci-Fi Thriller','Sci-Fi Drama','Action Crime',
 'Sci-Fi Action Adventure','Sci-Fi Action',
 'Action Adventure Superhero','Crime Drama Thriller',
 'Drama Romance','Crime Drama','Animation Comedy',
 'Animation Adventure','Animation Musical',
 'Drama Romance','Action Drama History',
 'Action Drama History','Drama Prison',
 'Sci-Fi Adventure','Action Superhero',
 'Action Superhero','Superhero Fantasy',
 'Action Superhero','Action Comedy Superhero',
 'Action Comedy Sci-Fi','Action Superhero',
 'Drama History War'],
 'description': [
 'A thief steals corporate secrets through dream invasion',
 'Astronauts travel through a wormhole near Saturn to save humanity',
 'Batman fights the Joker in a gripping Gotham crime thriller',
 'A marine on alien moon Pandora connects with blue native tribe',
 'A hacker discovers reality is a simulation run by machines',
 'The Avengers reverse the destruction caused by Thanos infinity stones',
 'Two gangsters get into trouble on a Los Angeles assignment',
 'A man with low IQ influences many major historical events',
 'An aging patriarch transfers control of his crime dynasty to his son',
 'A cowboy doll is threatened by the arrival of a new spaceman toy',
 'A clownfish searches the ocean to find his missing son Nemo',
 'A young lion prince flees after his father is murdered',
 'A rich woman falls in love with a poor artist on a ship',
 'A Roman general seeks revenge for the murder of his family',
 'Scottish warrior William Wallace revolts against the English king',
 'A banker in prison for murder befriends a lifer and escapes',
 'Scientist clones dinosaurs that run amok on a tropical island',
 'A teenager bitten by a radioactive spider gains superpowers',
 'A billionaire industrialist creates a powerful iron armor suit',
 'A surgeon gains magical powers after a life-changing accident',
 'A king defends his technologically advanced African nation',
 'Thor stripped of powers battles Hulk in a gladiator arena',
 'Misfit heroes fly through space saving the galaxy from villains',
 'A super soldier fights a corrupt organization to save America',
 'A Nazi party member saves Jewish workers from genocide in Poland',
 ]
}
df = pd.DataFrame(data)
df['combined'] = (df['title'] + ' ' +
 df['genres'] + ' ' +
 df['description'])
print('Dataset Shape:', df.shape)
print('Columns:', list(df.columns))
print(df[['title', 'genres']].head())

# Step 3: Text Preprocessing
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
def preprocess(text):
 text = str(text).lower()
 text = re.sub(r'[^a-zA-Z\s]', '', text)
 text = re.sub(r'\s+', ' ', text).strip()
 tokens = text.split()
 tokens = [t for t in tokens if t not in stop_words]
 tokens = [stemmer.stem(t) for t in tokens]
 return ' '.join(tokens)
df['clean'] = df['combined'].apply(preprocess)
print('\nPreprocessing complete.')
print('Sample clean text:', df['clean'].iloc[0])

# Step 4: TF-IDF Feature Extraction
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(df['clean'])
print(f'\nTF-IDF Matrix Shape: {tfidf_matrix.shape}')

# Step 5: Speech Recognition Function
def get_voice_query():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print('\nListening... Please speak your query:')
        recognizer.adjust_for_ambient_noise(source, duration=1)
        audio = recognizer.listen(source, timeout=5)
        try:
            query = recognizer.recognize_google(audio)
            print(f'Recognized: {query}')
            return query
        except sr.UnknownValueError:
            print('Could not understand. Using fallback.')
            return 'action superhero adventure'
        except sr.RequestError as e:
            print(f'Service error: {e}. Using fallback.')
            return 'action superhero adventure'


# Step 6: Recommendation Engine
def recommend(query, top_n=5):
 clean_q = preprocess(query)
 query_vec = vectorizer.transform([clean_q])
 scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
 top_idx = scores.argsort()[::-1][:top_n]
 results = df.iloc[top_idx][['title', 'genres']].copy()
 results['Similarity Score'] = scores[top_idx].round(4)
 results.index = range(1, top_n + 1)
 return results


# Step 7: Text-to-Speech Response
def speak(text):
 engine = pyttsx3.init()
 engine.setProperty('rate', 150)
 engine.setProperty('volume', 0.9)
 engine.say(text)
 engine.runAndWait()

 # Step 8: Run Dynamic Movie Recommendation System
print('\n' + '='*62) 
print(' VOICE-BASED MOVIE RECOMMENDATION SYSTEM') 
print('='*62)

while True:
    # Get input choice from the user
    print("\nDo you want to use voice or text input? (Type 'voice', 'text', or 'exit')")
    choice = input("Choice: ").strip().lower()
    
    if choice == 'exit':
        exit_msg = "Exiting the system. Have a great day!"
        print(exit_msg)
        try:
            speak(exit_msg)
        except Exception:
            pass
        break
    elif choice == 'voice':
        user_query = get_voice_query()
        if user_query.lower() in ['exit', 'stop', 'quit']:
            exit_msg = "Exiting the system. Have a great day!"
            print(exit_msg)
            try:
                speak(exit_msg)
            except Exception:
                pass
            break
    elif choice == 'text':
        user_query = input("\nEnter what kind of movie you want to watch: ")
    else:
        print("Invalid choice. Please try again.")
        continue

    print(f'\nUser Query : {user_query}') 
    print('-'*62) 

    # Process the single query
    results = recommend(user_query, top_n=5) 
    print(results.to_string()) 

    # Prepare the response
    response = 'Top recommendation is ' + results.iloc[0]['title'] 
    print(f'\nSpeaking : {response}')

    try:
        speak(response)
    except Exception as e:
        print(f"Could not speak response: {e}")

