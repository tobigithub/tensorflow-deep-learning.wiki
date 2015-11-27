The [word2vec example](https://tensorflow.googlesource.com/tensorflow/+/master/tensorflow/models/embedding) is an algorithm for computing continuous distributed representations of words. 

----
The installation is best done in a docker image or with a full bazel installation. In the docker image or main execute the following code Below. The wget command will load the [text8 corpus](http://mattmahoney.net/dc/textdata) (30 MByte/100 MByte extracted) which starts with _anarchism originated as a term of abuse_.

```
cd tensorflow
wget http://mattmahoney.net/dc/text8.zip -O text8.gz
gzip -d text8.gz -f
wget https://word2vec.googlecode.com/svn/trunk/questions-words.txt
bazel build -c opt tensorflow/models/embedding:all
```

which results in

````
root@fb729273837c:/tensorflow# bazel build -c opt tensorflow/models/embedding:all
INFO: Reading 'startup' options from /root/.bazelrc: --batch
INFO: Found 10 targets...
INFO: Elapsed time: 10.615s, Critical Path: 2.25s
```

After that we can start the example python file by using the manual command from the readme.

````
bazel-bin/tensorflow/models/embedding/word2vec_optimized \
  --train_data=text8 \
  --eval_data=questions-words.txt \
  --save_path=/tmp/
````


### Links

* [text8](http://mattmahoney.net/dc/textdata) - text8 corpus by Matt Mahoney
* [word2vec](https://code.google.com/p/word2vec/) - computing continuous distributed representations of words
* [word2vec@chalow](http://chalow.net/2014-05-21-1.html) - 手持ちの MacBook Air (OS X 10.9.2) で word2vec を動かしてみる
* [word2vec@cnblogs](http://www.cnblogs.com/wowarsenal/p/3293586.html) - 用中文把玩Google开源的Deep-Learning项目word2vec

