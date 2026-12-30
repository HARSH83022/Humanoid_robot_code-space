import os, glob

# Test glob
files = glob.glob('Sesotho [st] mp3-low/Sesotho/**/*.mp3', recursive=True)
print('glob:', len(files))

# Test os.walk
count = 0
sample = []
for root, dirs, fs in os.walk('Sesotho [st] mp3-low'):
    for f in fs:
        if f.lower().endswith('.mp3'):
            count += 1
            if len(sample) < 3:
                sample.append(os.path.join(root, f))
print('os.walk:', count)
for s in sample:
    print(' ', s)
