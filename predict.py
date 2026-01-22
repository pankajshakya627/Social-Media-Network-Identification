import requests, random
features = [[random.random() for _ in range(1433)] for _ in range(3)]
edge_index = [[0, 1, 1, 2], [1, 0, 2, 1]]
r = requests.post('http://localhost:8000/predict', json={'features': features, 'edge_index': edge_index})
print(r.json())