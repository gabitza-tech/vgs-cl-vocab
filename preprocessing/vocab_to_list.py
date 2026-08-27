import os
import sys

input_txt = sys.argv[1]

with open(input_txt,'r') as f:
    lines = f.readlines()
    
list_words = []
for line in lines:
    word = line.strip()
    list_words.append(word)
    
print(list_words)