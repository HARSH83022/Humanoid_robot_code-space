import soundfile as sf
d, r = sf.read('FLEURS_5_LANGUAGES/kaggle/working/FLEURS_5_LANGUAGES/Zulu/Zulu_1.wav')
print('WAV ok, shape:', d.shape, 'rate:', r)
