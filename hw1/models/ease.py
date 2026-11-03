import numpy as np

class EASE:
    def __init__(self, regularization=300.0):
        self.regularization = regularization

    def fit(self, X):
        self.X = X.tocsr().astype(np.float64)

        G = (self.X.T @ self.X).toarray()

        diagonal = np.diag_indices(G.shape[0])
        G[diagonal] += self.regularization

        P = np.linalg.inv(G)

        B = -P / np.diag(P)[None, :]

        B[diagonal] = 0.0

        self.B = B

        return self

    def predict(self, user_idx):
        scores = self.X[user_idx] @ self.B
        return np.asarray(scores).ravel()
