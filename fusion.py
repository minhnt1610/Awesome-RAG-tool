#Fusion class takes in 2 dictionaries composed of the 2 search's results and give out a list of top 5 best chunks by RRF
#the 2 dictionaries are [str, int] for chunk id as key and ranking as int

class Fusioner:

    def __init__(self, list1: dict, list2: dict, k = 60):
        self.list1 = list1
        self.list2 = list2
        self.k = k

        self.ranking = dict()

    # Ranking the scored chunks in the 2 dicts by RRF, 
    def rank(self, top_k: int = 5) -> list[str]:
        scores: dict[str, float] = {}

        #if a chunk_id dont have a rank from 1 of 2 search engines then default to 0 
    
        for chunk_id, position in self.list1.items():
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (self.k + position)

        for chunk_id, position in self.list2.items():
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (self.k + position)

        #Sort the dict to be in descending order, sorted defualts to ascending so must reverse. top_k to get the desired number of entries
        self.ranking = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)[:top_k]
        return self.ranking
