**Tensorflow (TF) benchmarks** will tell if the Terminator comes sooner or later (read the news, [artificial intelligence is the biggest threat to humanity](http://www.dailymail.co.uk/sciencetech/article-3143275/Artificial-intelligence-real-threat-robots-wipe-humanity-ACCIDENT-claims-expert.html) since cockroaches invaded the earth together with those [darn squirrels](https://www.google.com/?gws_rd=ssl#q=darn+squirrels)).

Based on the ML principle "don't believe benchmarks that you did not falsify yourself" I will try to benchmark my own systems. Unfortunately the (stubborn) WINDOWS snubbing by tensorflow limits my benchmarks to VMs. And no GPUs in virtual machines. Didn't Bill Gates recently save Google, they could be a bit more graceful, or was it [Apple](http://www.wired.com/2009/08/dayintech_0806/)? Anyway, here are some collections of benchmarks from different sources.

Benchmarks can be geared towards accuracy, standard deviations/errors, memory consumption, performance and other criteria. It becomes clear very soon that using tensorflow with CPUs only maybe cheap, but not very fast. See for example below the cifar10 example with dual GPU setups. 

----

### cifar10
This collection of [tensorflow cifar10](http://tensorflow.org/tutorials/deep_cnn/index.md) performance covers GPU and CPU performances from November 2015, sources are added below. Some explanation the cifar10 program tries to distinguish camels from pigeons, cats from dogs etc. Example/batch - the higher the better and sec/batch the lower the better. The list is not sorted, thanks to the ... markdown language.

| Num | Platform              | examples/sec | sec/batch | comment             | Perf/$    |
|-----|-----------------------|--------------|-----------|---------------------|-----------|
| 1   | 2x Geforce TitanX     | 796.7        |  0.161    | price: $2060        | 0.38          |
| 2   | 1x Geforce TitanX     | 550.1        |  0.233    | price: $1030        | 0.53          |
| 3   | i7-3770K & GTX 970    | 641.4        |  0.200    | price: $630 CPU+GPU | 1.01          |
| 4   | Xeon E5-2670 + 1 GPU  | 325.2        |  0.394    | Amazon g2.2xlarge   |           |
| 5   | Xeon E5-2670 + 4 GPUs | 337.9        |  0.379    | Amazon g2.8xlarge   |           |
| 6   | Tesla K40             | 350.0        |  0.250    | price: $3000        |           |
| 7   | Tesla K20             | NA           |  0.350    | price: $2000        |           |
| 8   | Core i7-2600K 4.2 GHz | 230.8        |  0.555    | price: $330         |           |

One interesting conclusion from the table above is, that with the Tesla K40 you get a premium tag but the performance does not really hold up to the three fold higher price. Example three with **i7-3770K & GTX 970** 


_Source 1:_   
Geforce TitanX, Core Clock 1127 MHz ; 3072 CUDA Cores; no CPU info.
[Source](http://d.hatena.ne.jp/shi3z/20151122/1448150781)

_Speed:_  
On a single Tesla K40, cifar10_train.py processes a single batch of 128 images
in 0.25-0.35 sec (i.e. 350 - 600 images /sec). The model reaches ~86%
accuracy after 100K steps in 8 hours of training time. ([source](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/models/image/cifar10/cifar10_eval.py))

_Speed:_  
On a g2.2xlarge: step 100, loss = 4.50 (325.2 examples/sec; 0.394 sec/batch)  
1x NVIDIA GRID K520 GPUs, each with 1,536 CUDA and 8 cores  Intel Xeon E5-2670

On a g2.8xlarge: step 100, loss = 4.49 (337.9 examples/sec; 0.379 sec/batch)  
4x NVIDIA GRID K520 GPUs, each with 1,536 CUDA cores and 32 threads of Intel Xeon E5-2670

doesn't seem like it is able to use the 4 GPU cards unfortunately :(  
[Source](https://gist.github.com/erikbern/78ba519b97b440e10640) and
[EC2 defs](https://aws.amazon.com/ec2/instance-types/)  

_Speed:_  
With batch_size 128.  
System        | Step Time (sec/batch)  |     Accuracy  
1 Tesla K20m  | 0.35-0.60              | ~86% at 60K steps  (5 hours)  
1 Tesla K40m  | 0.25-0.35              | ~86% at 100K steps (4 hours)  
[Source](https://tensorflow.googlesource.com/tensorflow/+/master/tensorflow/models/image/cifar10/cifar10_train.py)  

_Speed:_  
GeForce GTX 970 (4 Gbyte RAM and 1.253 GHz clock rate, 7Ghz memory clock rate) with 1664 CUDA Cores  
CPU: i7-3770K CPU @ 3.50GHz  CPU has 8 threads and 4 cores  
[Source](http://qiita.com/naomi7325/items/789b256a2c61dbe8ed00)  




----

LINKS:

[AI will end humanity](http://www.bbc.com/news/technology-30290540) - Stephen Hawking warns artificial intelligence could end mankind

[ConvNet Benchmarks] (https://github.com/soumith/convnet-benchmarks/blob/master/README.md) - benchmarking convolutional neural network implementations such as Narvana or caffe

[Pick a DL algorithm](http://venturebeat.com/2015/11/14/deep-learning-frameworks/) - deep learning frameworks surveyed by VentureBeat

[Samsung Veles](https://velesnet.ml/benchmarks/) - Benchmarks for Samsung Veles deep learning


