import numpy as np
c = np.array([[1, 0, 0, 0, 0, 0, 0]])
#↓「平均0・標準偏差1の正規分布（ガウス分布）」からランダムに数を取り出して、7行3列の行列を作る
#randn:平均0・標準偏差1の正規分布（Normal Distribution）から値を生成
W = np.random,randn(7, 3)
h = np.dot(c, W)
print(h)