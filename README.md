# Contextual Bandit Recommendation Simulator

Compare movie popularity, item collaborative filtering, and contextual LinUCB.
For each warm user, form slates of disjoint positively or negatively rated movies from
after a global time cutoff. Popularity and item co-rating features use only the
earlier ratings. A synthetic logger chooses one movie uniformly from each slate.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --output replay.json --seeds 5
```

A policy observes a reward only when its choice equals the logged action. LinUCB
updates on those accepted events only. A rating of at least four is a positive reward.
The report includes matches, observed reward, and seed averages. The slates consist
of movies the user actually rated, which is a hindsight selection. Original MovieLens
exposures and propensities are unavailable. This seeded replay demonstrates the method
under a simulated logger and cannot estimate an online recommendation policy's impact.

Data is fetched from the [GroupLens development dataset](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)
and is not redistributed. Its terms limit commercial use. Cite F. Maxwell Harper and
Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS, 2015.
