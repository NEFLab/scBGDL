# Graph-based Deep Learning for Integrating Single-Cell and Bulk Transcriptomic Data to Identify Clinical Cancer Subtypes
scBGDL integrates single-cell and bulk transcriptomic data to construct sample-specific gene graphs and utilizes graph-based deep learning with self-attention mechanisms to enhance survival prediction and cancer subtype classification, thereby improving the precision of cancer subtype evaluation.The workflow of the proposed scBGDL is illustrated in Figure：
<div align="center">
  <img src="https://github.com/user-attachments/assets/3dd3dda8-899c-4cf6-b0e5-a048733fbbab" alt="workflow" width="500">
</div>
<HR>

### datasets
+ clinical_data: Clinical information of each cohort, stored in csv format. At least three columns, id, event time and event state are required for training or obtaining evaluation results.
+ WSIs: Store whole slide images of each cohort.
+ patches: Store patches extracted from WSIs.
+ graphs: Store graph representation of WSIs.
+ gradients: Store gradients of patches in TCGA discovery cohort.

