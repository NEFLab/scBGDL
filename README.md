# Graph-based Deep Learning for Integrating Single-Cell and Bulk Transcriptomic Data to Identify Clinical Cancer Subtypes
scBGDL integrates single-cell and bulk transcriptomic data to construct sample-specific gene graphs and utilizes graph-based deep learning with self-attention mechanisms to enhance survival prediction and cancer subtype classification, thereby improving the precision of cancer subtype evaluation.The workflow of the proposed scBGDL is illustrated in Figure：
<div align="center">
  <img src="https://github.com/user-attachments/assets/3dd3dda8-899c-4cf6-b0e5-a048733fbbab" alt="workflow" width="500">
</div>
<HR>

### datasets
+ Survival_data: Survival information of each cohort, stored in csv format. At least three columns, id, survival time and survival state are required.
+ RNAseq expression: Store RNAseq expression of each cohort.
+ Single cell expression: Store Single cell expression.
+ Key genes: Store key genes for clinical sample.
+ graphs: Store graph representation of  clinical samples in each cohort.
