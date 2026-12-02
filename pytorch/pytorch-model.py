import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

df = pd.read_csv('dataset/streaming_show_hits.csv')
print(df.columns.tolist())

X = torch.tensor(df[["release_year", "budget_musd"]].values,dtype=torch.float32)
y = torch.tensor(df["imdb_rating"].values,dtype=torch.float32).reshape(-1, 1)

X_mean = X.mean(dim=0)
X_std = X.std(dim=0)

X = (X - X_mean) / X_std

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 1)
)

loss_fn = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(100):

    predictions = model(X)

    loss = loss_fn(predictions, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(epoch, loss.item())

model.eval()

with torch.no_grad():
    new_data = torch.tensor([[2020., 50.]])

    new_data = (new_data - X_mean) / X_std

    prediction = model(new_data)

    print("Predicted IMDb rating:", prediction.item())