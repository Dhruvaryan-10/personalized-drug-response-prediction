import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


def train_autoencoder():

    print("Loading dataset...")
    df = pd.read_csv("data/processed/ml_dataset.csv")

    X = df.drop(columns=["ln_ic50"]).values
    X = torch.tensor(X, dtype=torch.float32)

    input_dim = X.shape[1]
    latent_dim = 128  # you can change later

    print("Input shape:", X.shape)

    # Model
    class Autoencoder(nn.Module):
        def __init__(self):
            super().__init__()

            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.ReLU(),
                nn.Linear(512, latent_dim)
            )

            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 512),
                nn.ReLU(),
                nn.Linear(512, input_dim)
            )

        def forward(self, x):
            z = self.encoder(x)
            x_recon = self.decoder(z)
            return x_recon, z

    model = Autoencoder()

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("Training Autoencoder...")

    epochs = 20

    for epoch in range(epochs):

        optimizer.zero_grad()

        recon, _ = model(X)
        loss = criterion(recon, X)

        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

    # Extract features
    with torch.no_grad():
        _, latent = model(X)

    latent_df = pd.DataFrame(latent.numpy())

    latent_df.to_csv("data/processed/autoencoder_features.csv", index=False)

    print("✅ Autoencoder features saved!")
    print("New shape:", latent_df.shape)


if __name__ == "__main__":
    train_autoencoder()