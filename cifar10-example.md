The [cifar10.py example](https://tensorflow.googlesource.com/tensorflow/+/master/tensorflow/models/image/cifar10/cifar10.py)  is a classic example for image classifications using convolutional neural networks. As explained on the [cifar10 website](https://www.cs.toronto.edu/~kriz/cifar.html) this small dataset consists of  60,000 32x32 colour images in 10 classes (airplanes, automobiles, birds, cats, deers, dogs, frogs, horses, ships and trucks).


![catdog](https://cloud.githubusercontent.com/assets/2569565/11321975/923a262a-9089-11e5-8c4c-8ad9cd48da6c.jpeg)  
Wikipedia catdog: Peter Hannan Productions.


Historically seen it is interesting that tensorflow also derives from an older Google project [cuda-convnet](https://code.google.com/p/cuda-convnet2/) which is a high-performance C++/CUDA implementation of convolutional neural networks. On a side note, there was also a the cifar10 Kaggle competition that used the same data set and achived  95.53% accuracy with a different algorithm.

----

Before we can start we need to clone tensorflow repository or download locally with

````
git clone https://github.com/tensorflow/tensorflow.git
````

Then we can change into the tensorflow directory and start 

````
python tensorflow/models/image/cifar10/cifar10.py
````



After starting the program will create /tmp/cifar10_data

````
vm@ubuntu:/tmp/cifar10_data/cifar-10-batches-bin$ ls -l
total 180104
-rw-r--r-- 1 vm vm       61 Jun  4  2009 batches.meta.txt
-rw-r--r-- 1 vm vm 30730000 Jun  4  2009 data_batch_1.bin
-rw-r--r-- 1 vm vm 30730000 Jun  4  2009 data_batch_2.bin
-rw-r--r-- 1 vm vm 30730000 Jun  4  2009 data_batch_3.bin
-rw-r--r-- 1 vm vm 30730000 Jun  4  2009 data_batch_4.bin
-rw-r--r-- 1 vm vm 30730000 Jun  4  2009 data_batch_5.bin
-rw-r--r-- 1 vm vm       88 Jun  4  2009 readme.html
-rw-r--r-- 1 vm vm 30730000 Jun  4  2009 test_batch.bin
````
and  /tmp/cifar10_train which contains run time checkpoints.

```
vm@ubuntu:/tmp/cifar10_train$ ls -l
total 107100
-rw-r--r-- 1 vm vm      395 Nov 21 16:01 checkpoint
-rw-r--r-- 1 vm vm 66896835 Nov 21 16:02 events.out.tfevents.1448090579.ubuntu
-rw-r--r-- 1 vm vm  8549875 Nov 21 15:41 model.ckpt-100000
-rw-r--r-- 1 vm vm  8549875 Nov 21 15:51 model.ckpt-101000
-rw-r--r-- 1 vm vm  8549875 Nov 21 16:01 model.ckpt-102000
-rw-r--r-- 1 vm vm  8549875 Nov 21 15:21 model.ckpt-98000
-rw-r--r-- 1 vm vm  8549875 Nov 21 15:31 model.ckpt-99000

```

The performance curve below for a 8 thread (4 core) core i7-2600K @ 4.2 Ghz shows a different utilization from the MNIST10 example which had spikes. Here the CPU utilization in the VM is somewhat flat, but not at 100%. Outside testing shows that turbo boost > 4 Ghz is consistently on.

![tensorflow-cifar10-cpu-profile](https://cloud.githubusercontent.com/assets/2569565/11321221/5bb0e56c-906b-11e5-8e3c-affd090c6768.PNG)

The program will then run endlessly on a CPU only. I suspected 4 hours on GPU (see benchmarks) and maybe 8 hours on a CPU only tensorflow. So far my hair is growing and getting gray. According to my task manager I am sitting here since 3 days and 6 hours.  

```
2015-11-21 17:11:43.034482: step 108870, loss = 0.59 (218.6 examples/sec; 0.586 sec/batch)
2015-11-21 17:11:48.960857: step 108880, loss = 0.75 (206.5 examples/sec; 0.620 sec/batch)
2015-11-21 17:11:55.013029: step 108890, loss = 0.81 (215.8 examples/sec; 0.593 sec/batch)
2015-11-21 17:12:00.956251: step 108900, loss = 0.71 (221.9 examples/sec; 0.577 sec/batch)
2015-11-21 17:12:07.660601: step 108910, loss = 0.57 (204.3 examples/sec; 0.627 sec/batch)
2015-11-21 17:12:13.678137: step 108920, loss = 0.70 (218.0 examples/sec; 0.587 sec/batch)
2015-11-21 17:12:19.716222: step 108930, loss = 0.70 (210.3 examples/sec; 0.609 sec/batch)
2015-11-21 17:12:25.684618: step 108940, loss = 0.57 (216.6 examples/sec; 0.591 sec/batch)
```

Training result:
According to the [source code] (https://tensorflow.googlesource.com/tensorflow/+/master/tensorflow/models/image/cifar10/cifar10_train.py) the training accuracy with cifar10_train.py achieves ~86% accuracy after 100K steps (256 epochs of data) as judged by cifar10_eval.py.

````
# Source: cifar10_train.py
Speed: With batch_size 128.
System        | Step Time (sec/batch)  |     Accuracy
------------------------------------------------------------------
1 Tesla K20m  | 0.35-0.60              | ~86% at 60K steps  (5 hours)
1 Tesla K40m  | 0.25-0.35              | ~86% at 100K steps (4 hours)
````



----
### Links
* [cifar10@Kaggle](http://blog.kaggle.com/2015/01/02/cifar-10-competition-winners-interviews-with-dr-ben-graham-phil-culliton-zygmunt-zajac/) - the cifar-10 Kaggle competition winner with 95.53% accuracy

* [cifar10@qiita](http://qiita.com/naomi7325/items/789b256a2c61dbe8ed00) - cifar10 and TensorFlow (GPU版) を Ubuntu にインストールしてみた

* [cifar@tensorboard](http://tensorflow.org/tensorboard/cifar.html) - Investigating variable input/output on Tesla GPUs
