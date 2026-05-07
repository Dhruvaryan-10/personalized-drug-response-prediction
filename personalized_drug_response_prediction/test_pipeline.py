# test_pipeline.py

from src.recommendation.recommend import recommend

results = recommend()

print("\nFinal output shape:", results.shape)