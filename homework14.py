import gtts
import speech_recognition as sr
import librosa
import soundfile as sf

def synthesize(text, lang, filename):
    '''
    Use gtts.gTTS(text=text, lang=lang) to synthesize speech,
    then write it to filename.
    '''
    tts = gtts.gTTS(text=text, lang=lang)
    tts.save(filename)


def make_a_corpus(texts, languages, filenames):
    '''
    Create many speech files, convert MP3 to WAV,
    and recognize them using SpeechRecognition.
    '''
    recognizer = sr.Recognizer()
    recognized_texts = []

    for text, lang, root in zip(texts, languages, filenames):

        mp3_file = root + ".mp3"
        wav_file = root + ".wav"

        # Synthesize speech
        synthesize(text, lang, mp3_file)

        # Convert MP3 to WAV
        audio, Fs = librosa.load(mp3_file, sr=None)
        sf.write(wav_file, audio, Fs)

        # Recognize speech
        with sr.AudioFile(wav_file) as source:
            audio_data = recognizer.record(source)

        recognized = recognizer.recognize_google(
            audio_data,
            language=lang
        )

        recognized_texts.append(recognized)

    return recognized_texts