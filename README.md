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
<HR>

### Usage
Please adhere to the following workflow for using scBGDL:

+ Configuration Environment.
+ Create a folder for your data in datasets and download datasets.
+ Use get_Sample-Specific_KeyGenes.py to identify the key genes for each clinical sample.
+ Use conceptualize_Sample-Specific_graph.py to obtain graph representation for each clinical sample.
+ Run train.py to train the GDL model. When training is complete you can use this GDL model to calculate OCDPI (Ovarian Cancer Digital Pathology Index) from each WSI.
+ Using construct_OCDPI/evaluation.py you can obtain the evaluation results of the survival prediction performance of the GDL model.
