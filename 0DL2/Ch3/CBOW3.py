#CBOWの学習
import sys
sys.path.append('..')  # 親ディレクトリのファイルをインポートするための設定
from common.trainer import Trainer
from common.optimizer import Adam
from simple_cbow import SimpleCBOW
from common.util import preprocess, create_contexts_target, convert_one_hot


window_size = 1
hidden_size = 5
batch_size = 3
max_epoch = 1000

text = 'You say goodbye and I say hello.'
corpus, word_to_id, id_to_word = preprocess(text)

vocab_size = len(word_to_id)
contexts, target = create_contexts_target(corpus, window_size)
target = convert_one_hot(target, vocab_size)
contexts = convert_one_hot(contexts, vocab_size)

#Adamでパラメータ更新
model = SimpleCBOW(vocab_size, hidden_size)
optimizer = Adam()
trainer = Trainer(model, optimizer)#ch1の

trainer.fit(contexts, target, max_epoch, batch_size)
trainer.plot()

word_vecs = model.word_vecs#入力側のMatMulレイヤの重み
for word_id, word in id_to_word.items():
    print(word, word_vecs[word_id])
#出力
#you[-0.9031807 -1.0374491 -1.4682057 -1.3216232 0.93127245]
#say ...
#...
#.[1.0985303 1.1642815 1.4365371 1.3974973 -1.0714306]
#これが単語の分散表現：「単語の意味」をうまく捉えたベクトル表現
#コーパスを大きくすればもっとよくなるよ