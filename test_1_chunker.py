import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chunker import (
    Chunk,
    Sentence,
    build_windows,
    breakpoints_to_char_offsets,
    chunk_lookup,
    find_breakpoints,
    pairwise_distances,
    semantic_chunk_document,
    split_into_sentences,
    embed_windows
)
from embed import Embedder

embedder = Embedder()

text = "Agriculture-sourced, non-point groundwater contamination (nitrate) is a serious concern from the drinking water crisis aspect across the agrarian world. India is one of the largest consumers of nitrogen fertilizers in SouthAsia as well as in the world but groundwater nitrate lacks critical attention as a wide-scale drinking water pollutant in the country. Our study provides the first documentation of the distribution of groundwater nitrate and the extent of elevated nitrate contamination across India, along with the delineation of the temporal trends and the natural and anthropogenic factors that influence such occurrence of groundwater nitrate. High resolution, annual-scale spatio-temporal variability of groundwater nitrate concentration and consequent contamination was delineated using groundwater nitrate measurements from ~3 million drinking water wells spread across 7038 administrative blocks between 2010 and 2017 in India. An average 8% of the studied blocks were found affected by elevated groundwater nitrate (> 45 mg/L). Depth-dependent trend demonstrated that nitrate concentrations were about 14% higher in shallow water wells (≤ 35 m) than deep wells (>35 m). The overall temporal trend of groundwater nitrate concentration was decreasing slightly nationwide in the study period. The correlation tests and causality test results indicated that the spatial distribution of groundwater nitrate was significantly associated with agricultural N-fertilizer usage, whereas the decreasing temporal trend corresponded with the overall reduced N-fertilizer usage during the study period. Spatial autocorrelation analysis identified the clustering of high nitrate areas in central, north, and southern India, specifically in areas with higher fertilizer usage. We estimate about 71 million Indians possibly exposed to elevated groundwater nitrate concentrations and the majority of them reside in rural areas. Thus, this study provides the previously unrecognized, wide-scale, anthropogenic, diffused groundwater nitrate contamination across India. 1. Introduction In recent decades, access to safe water to society is challenging due to emerging water-quality-related issues. Due to growing shortages and apprehension of microbiological contaminants in surface water sources, groundwater faces increasing stress to cope with agricultural, industrial, and drinking water requirements worldwide. At least half of the global population uses groundwater for drinking (World Water Assessment Programme (WWAP), 2012). India relies on groundwater to meet 85% of its rural-population drinking water demand and 60% agricultural water requirements (Bank, 2010). Nevertheless, anthropogenic activities like overexploitation (Daskalaki and Voudouris, 2008; Khezzani and Bouchemal, 2018), application of fertilizers for greater crop yields (Jiang et al, 2009; Zhang et al, 2018), improper sanitation and sewage treatment systems, industrial development (McDonough et al, 2020), and population growth (Sridharan and Nathan, 2017) have caused deterioration of groundwater resources in both quantity and quality. Nitrate is considered as the most pervasive chemical contaminant found in groundwater (Past´en-Zapata et al, 2014; Spalding and Exner, 1993) and encounters of elevated groundwater nitrate are evident around the globe. Various anthropogenic and natural processes can introduce nitrate in groundwater like the application of nitrogen (N) fertilizers (Kim et al., 2015; Re et al, 2017; Shalev et al, 2015; Zhang et al, 2020), and animal manure (Torres-Martínez et al, 2020; Widory et al, 2005), usage of sewage effluent in irrigation (Buvaneshwari et al, 2017; Liu et al, 2006), leaky urban sewage systems (Karunanidhi et al., 2020; Lapworth et al, 2017) and microbial nitrification process (Bhanja et al, 2019b). Elevated nitrate concentration in groundwater is a major environmental concern around the world, particularly for shallow aquifers underneath agricultural areas with excessive application of N fertilizers (Nolan et al, 2018; Zhang et al, 2018). Large areal extents dominated by agricultural activities in the north and northwest parts of China (Chen et al, 2018; Chen et al, 2017; Gu et al, 2013; Qian et al, 2020) and the central valley plains, central California, Pennsylvania Piedmont and eastern coastal plains in the United States (Chaudhuri and Ale, 2014; Pennino et al, 2020) face elevated groundwater nitrate problems. Groundwater nitrate contamination is also observed in the United Kingdom (Macdonald et al, 2018), Germany (Steege et al, 2001), Denmark (Hansen et al, 2019), the Mekong delta of Vietnam (Tran et al, 2020) and in parts of Africa (Lapworth et al, 2017; Ouedraogo et al, 2019). In India, the economy is mostly dominated by agriculture, and after the green revolution in 1960, agriculture turned into an industrial system (Duttagupta et al, 2018). During this period, application of modern technologies, like the intensive usage of cheaper synthetic fertilizers, had increased many folds to escalate the crop yield (Kumar et al, 2017; Murgai et al, 2001). But the resultant high nitrate levels degrade groundwater quality, and ingestion of such contaminated groundwater poses fatal human health risks (Ahada and Suthar, 2018; Brender et al, 2013; Fan et al, 1987; van Maanen et al, 1994; Weyer et al, 2001). Therefore, it is vital to understand the occurrence of nitrate in groundwater in India. A tortilla is a thin, circular unleavened flatbread, originally made from corn (maize) and now also made of wheat flour. The corn tortilla is a staple food in most of Mexico and Central America, while the flour tortilla is typical of Northern Mexican and Mexican-American cuisine. The tortilla has become popular across the world. Corn tortillas are made by treating corn with limewater, a process known as nixtamalization, forming a dough known as masa, which is baked on a griddle. Flour tortillas are made of refined wheat flour, water, and shortening, and are generally larger than corn tortillas. Both types are commonly industrially produced, with corn tortillas usually using a dehydrated form of masa called masa harina. Tortillas are soft but quickly become stale. They are high in calories but lack essential nutrients. Fresh tortillas can be used to carry various ingredients, forming dishes such as the taco, burrito, enchilada, and quesadilla. They may instead be used as a spoon to pick up accompanying food. Other uses of tortillas include fried products such as tostadas and tortilla chips and dishes such as tortilla soup. Tortillas were first made by ancient peoples of Mesoamerica, where corn was an important crop. Corn tortillas became a cornerstone of Mesoamerican cuisine as complex societies formed, including the Oaxaca Valley and the Aztec civilization. Tortillas also spread to the Maya civilization. After the 16th-century Spanish conquest of Mexico, corn tortillas remained popular among indigenous communities. Flour tortillas were invented after the Spanish introduced wheat to Mexico, becoming common among settlers of Northern Mexico. The flour tortilla remained popular in parts of Mexico that became part of the United States, including Texas and California. Mass-produced tortillas became common in the 1950s, using tortilla machines and masa harina. Tortillas became common globally in the early 21st century. The tortilla is the most consumed food in Mexican and Central American cuisine, as well as a national symbol of Mexico. Rural indigenous communities of Mexico frequently prepare corn tortillas at home, while the urban population purchases tortillas from bakeries known as tortillerias or from supermarkets. Tortillas are also common in the United States due to Hispanic influence. Mexican food establishments and manufacturers such as Gruma have made tortillas a global industry."


text_dict = {"text" : text,
             "id" : "000",
             "title": "sample_text"
                }


splitted_sentences = split_into_sentences(text)

print("--- splitted sentences by '.' ---")
for i in splitted_sentences:
    print(i.text)

windows = build_windows(splitted_sentences) 
vectors = embed_windows(windows, embedder)

print("---embedded vectors ---")
print(vectors[0])

distances = pairwise_distances(vectors)
print("--- cosine distances list (index i is distances between vector i and i + 1) ---")
print([round(float(d), 3) for d in distances])

print("--- breakpoints ---")
breakpoints = find_breakpoints(distances)
print(breakpoints)

print( " --- offsets ---")
offsets = breakpoints_to_char_offsets(windows,breakpoints)
print(offsets)


chunks = semantic_chunk_document(text_dict)

print("--- semantically splitted chunks ---")

for c in chunks:
    print(c.text)
    print( " -------")














