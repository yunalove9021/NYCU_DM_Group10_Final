import stanza
stanza.download('en') 
import pandas as pd
from tqdm import tqdm
import os
import json
nlp = stanza.Pipeline(lang="en", processors="tokenize,pos,lemma,depparse")

def sentence_to_graph(sentence):
    graph = {
        "root": None,
        "nodes": {},
        "edges": []
    }
    for word in sentence.words:
        graph["nodes"][word.id] = word.text
        if word.head == 0:
            graph["root"] = word.id
        else:
            graph["edges"].append([
                word.head,
                word.deprel,
                word.id
            ])
    return graph

def parser(df):
    all_dep = {}
    for i in tqdm(range(len(df))):
        dep = {}
        index  = df['Id'][i]
        texts = df['tweet'][i]
        doc = nlp(texts)
        num = 1
        for sentence in doc.sentences:
            dep[fr'sentence_{num}'] = sentence_to_graph(sentence)
            num+=1
        all_dep[str(index)] = {"sentence_count" : num,
                            "dependency_graph": dep
                            }
    return all_dep

def main():
    data_path = './data/'
    files = os.listdir(data_path)
    for file in files:
        if 'after_preprocess.csv' in file:
            df = pd.read_csv(data_path+file, index_col = 0)
            print(fr'{file} 處理中...')
            all_dep = parser(df)
            file = file.replace('.csv', '') 
            with open(fr'./data/features/dependency_tree/{file}_dep.json', 'w') as f:
                json.dump(all_dep, f)
    return None

if __name__ == "__main__":
    main()