The [word2vec example](https://tensorflow.googlesource.com/tensorflow/+/master/tensorflow/models/embedding) is an

----
The installation is best done in a docker image or with a full bazel installation. In the docker image or main execute the following code Below. The wget command will load the [text8 corpus](http://mattmahoney.net/dc/textdata) (30 MByte/100 MByte extracted) which starts with _anarchism originated as a term of abuse_.

```
cd tensorflow
wget http://mattmahoney.net/dc/text8.zip -O text8.gz
gzip -d text8.gz -f
wget https://word2vec.googlecode.com/svn/trunk/questions-words.txt
bazel build -c opt tensorflow/models/embedding:all
```


### Links

[text8](http://mattmahoney.net/dc/textdata) - text8 corpus by Matt Mahoney