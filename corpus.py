from pdf_loader import time_machine_corpus

DOCUMENTS =[
    {
        "id": "doc_0",
        "title": "Pick and Roll",
        "dataset": "basketball",
        "text": (
            "The pick and roll is the most common two-man action in basketball. The ball handler "
            "dribbles toward a teammate's screen, forcing the defense to make a decision. If the "
            "defender goes under the screen, the ball handler has an open mid-range shot. If the "
            "defender goes over, the screener rolls to the basket for a layup or dunk. If the "
            "defense switches, the offense seeks a size mismatch to exploit. Modern NBA offenses "
            "run pick and roll actions dozens of times per game, making it the backbone of both "
            "point guard development and big-man evaluation."
        ),
    },
    {
        "id": "doc_1",
        "title": "Three-Point Revolution",
        "dataset": "basketball",
        "text": (
            "The three-point line was added to the NBA in 1979 but remained underutilized for "
            "decades. The analytics revolution, accelerated by teams like the Houston Rockets under "
            "Daryl Morey, demonstrated that three-point attempts and layups are the highest-value "
            "shots in basketball — mid-range jumpers offer similar difficulty for one fewer point. "
            "This insight shifted team strategies dramatically: league-wide three-point attempt "
            "rate roughly tripled between 2000 and 2020. Players like Stephen Curry pushed the "
            "boundaries of three-point range and volume, making deep off-dribble threes a viable "
            "offensive weapon."
        ),
    },
    {
        "id": "doc_2",
        "title": "Zone Defense",
        "dataset": "basketball",
        "text": (
            "Zone defense assigns each defender a court area rather than a specific opponent. "
            "The 2-3 zone places two defenders near the free-throw line and three along the "
            "baseline, protecting the paint against dribble penetration and post scoring. Its "
            "weakness is the perimeter: sharp ball movement can find open shooters in the gaps. "
            "The 3-2 zone does the opposite, pressuring ball handlers while guarding the corners. "
            "Zone defense is often used to disrupt an opponent's rhythm, hide a foul-prone "
            "defender, or conserve energy — but elite shooting teams can exploit it systematically."
        ),
    },
    {
        "id": "doc_3",
        "title": "NBA Salary Cap",
        "dataset": "basketball",
        "text": (
            "The NBA salary cap is a soft cap: teams can exceed it by using defined exceptions "
            "such as the Bird exception, which allows re-signing a team's own free agents "
            "regardless of cap space. The luxury tax is a financial penalty applied to payrolls "
            "above a second threshold; repeat offenders above the 'apron' face the most severe "
            "restrictions. The cap figure is calculated as a percentage of Basketball Related "
            "Income (BRI) split between owners and players, renegotiated in each collective "
            "bargaining agreement. Max contract values are tied to years of service and individual "
            "award criteria."
        ),
    },
    {
        "id": "doc_4",
        "title": "Player Load Management",
        "dataset": "basketball",
        "text": (
            "Load management refers to strategically resting players to reduce injury risk over "
            "an 82-game season. Teams use wearable sensors and biometric data to track player "
            "exertion, sleep quality, and recovery. Stars with chronic conditions — knee tendinitis, "
            "back problems — are often held out of back-to-back games. The NBA has pushed back "
            "against high-profile rest decisions during nationally televised games, introducing "
            "player availability requirements tied to revenue sharing. The tension between "
            "maximizing playoff readiness and regular-season entertainment remains unresolved."
        ),
    },
    {
        "id": "doc_5",
        "title": "Advanced Basketball Statistics",
        "dataset": "basketball",
        "text": (
            "Modern basketball analytics go well beyond points, rebounds, and assists. Player "
            "Efficiency Rating (PER) normalizes per-minute production but overweights scoring. "
            "True Shooting Percentage (TS%) accounts for the added value of three-pointers and "
            "free throws. Box Plus/Minus (BPM) estimates a player's per-100-possession point "
            "differential versus a league-average player. RAPTOR and LEBRON are newer metrics "
            "that incorporate tracking data — speed, distance covered, shot quality — to capture "
            "defensive impact that box scores miss entirely. No single metric tells the full story."
        ),
    },
    {
        "id": "doc_6",
        "title": "NBA Draft Process",
        "dataset": "basketball",
        "text": (
            "The NBA Draft consists of two rounds totaling 60 picks. Lottery teams — those that "
            "missed the playoffs — compete in a weighted drawing for the top four picks, with the "
            "worst record receiving the highest odds. Teams scout prospects through college games, "
            "the G League, overseas leagues, and individual pre-draft workouts. Combine "
            "measurements (wingspan, vertical leap, hand size) supplement film evaluation. "
            "Second-round picks carry no guaranteed contracts by default, making them high-risk "
            "high-upside selections. International players can be drafted and then stashed abroad "
            "for multiple seasons."
        ),
    },
    {
        "id": "doc_7",
        "title": "History of Basketball",
        "dataset": "basketball",
        "text": (
            "Basketball was invented in December 1891 by Dr. James Naismith, a Canadian physical "
            "education instructor at a YMCA in Springfield, Massachusetts. He nailed peach baskets "
            "to an elevated track and wrote 13 original rules. The sport spread rapidly through "
            "YMCAs and colleges, becoming a global game by the early 20th century. The NBA was "
            "founded in 1946 as the Basketball Association of America, merging with the rival "
            "National Basketball League in 1949. The introduction of the 24-second shot clock in "
            "1954 transformed the pace of play, eliminating stall tactics and dramatically "
            "increasing scoring."
        ),
    },
    # --- Unrelated topic (culinary science) added for testing retrieval filters ---
    {
        "id": "doc_8",
        "title": "The Maillard Reaction",
        "dataset": "Food_science",
        "text": (
            "The Maillard reaction is a chemical process between amino acids and reducing sugars "
            "that gives browned food its distinctive flavor. Named after French chemist "
            "Louis-Camille Maillard, it begins around 140-165°C (280-330°F), which is why boiling "
            "or steaming food never produces the same complexity as roasting, searing, or grilling. "
            "The reaction produces hundreds of flavor compounds, from nutty and toasty notes to "
            "deep umami undertones. It's distinct from caramelization, which only involves sugar "
            "breaking down under heat without amino acids. Chefs exploit the Maillard reaction "
            "deliberately by patting meat dry before searing, since surface moisture keeps the "
            "temperature capped near 100°C until it evaporates."
        ),
    },
    {
        "id": "doc_9",
        "title": "Sourdough Fermentation",
        "dataset": "Food_science",
        "text": (
            "Sourdough bread relies on a wild culture of yeast and lactic acid bacteria living in "
            "a flour-and-water starter, rather than commercial baker's yeast. The bacteria produce "
            "lactic and acetic acid, giving sourdough its characteristic tang, while the wild yeast "
            "produces carbon dioxide that leavens the dough more slowly than commercial yeast. This "
            "extended fermentation time — often 12 to 24 hours in a cold retard — breaks down "
            "gluten structures and phytic acid, which some argue makes sourdough easier to digest "
            "than bread made with fast-acting yeast. Maintaining a starter requires regular feeding "
            "with fresh flour and water to keep the microbial culture active and balanced."
        ),
    },
    {
        "id": "doc_10",
        "title": "Coffee Extraction Basics",
        "dataset": "Food_science",
        "text": (
            "Coffee extraction describes how much soluble material is pulled from ground coffee "
            "into water. Under-extraction leaves a sour, thin cup because acids dissolve fastest; "
            "over-extraction produces bitterness as harsher compounds are pulled out later in the "
            "brew. Grind size, water temperature, and contact time are the three main levers: a "
            "finer grind increases surface area and speeds extraction, while hotter water and "
            "longer steeping times do the same. Espresso uses a fine grind with high pressure over "
            "roughly 25-30 seconds, while pour-over methods use a coarser grind and gravity over "
            "several minutes. Baristas target an extraction yield of around 18-22% for balanced "
            "flavor."
        ),
    },
    {
        "id": "doc_11",
        "title": "Knife Steel Composition",
        "dataset": "Food_science",
        "text": (
            "Kitchen knife blades are typically made from either carbon steel or stainless steel, "
            "each involving tradeoffs. Carbon steel holds a sharper edge longer and is easier to "
            "resharpen but corrodes and stains if left wet, requiring diligent drying and "
            "occasional oiling. Stainless steel resists rust because of a chromium content above "
            "roughly 10.5%, which forms a passive oxide layer, but it's generally softer and dulls "
            "faster. Modern powder metallurgy steels, like those used in high-end Japanese knives, "
            "blend fine carbide particles to achieve both edge retention and corrosion resistance, "
            "though at a higher cost and increased brittleness. Blade hardness is measured on the "
            "Rockwell C scale, with most kitchen knives falling between 56 and 62 HRC."
        ),
    },
    {
        "id": "doc_12",
        "title": "Emulsification in Sauces",
        "dataset": "Food_science",
        "text": (
            "An emulsion suspends two liquids that would normally separate, such as oil and water, "
            "into a stable mixture. Mayonnaise and hollandaise both rely on egg yolk lecithin as an "
            "emulsifier: the lecithin molecule has a water-loving head and a fat-loving tail, "
            "allowing it to bridge oil droplets throughout the water phase. Adding oil too quickly "
            "overwhelms the emulsifier's capacity and causes the sauce to 'break,' separating back "
            "into an oily layer and a watery layer. This can often be fixed by whisking the broken "
            "mixture slowly into a fresh yolk. Vinaigrettes are typically temporary emulsions that "
            "separate within minutes without a stabilizer like mustard or honey."
        ),
    },
]

DOCUMENTS.extend(time_machine_corpus)

DOCUMENTS.append(
    {
        "id" : "doc_14",
        "title": "Thap cam text",
        "dataset": "Wiki",
        "text": ("Agriculture-sourced, non-point groundwater contamination (nitrate) is a serious concern from the drinking water crisis aspect across the agrarian world. India is one of the largest consumers of nitrogen fertilizers in SouthAsia as well as in the world but groundwater nitrate lacks critical attention as a wide-scale drinking water pollutant in the country. Our study provides the first documentation of the distribution of groundwater nitrate and the extent of elevated nitrate contamination across India, along with the delineation of the temporal trends and the natural and anthropogenic factors that influence such occurrence of groundwater nitrate. High resolution, annual-scale spatio-temporal variability of groundwater nitrate concentration and consequent contamination was delineated using groundwater nitrate measurements from ~3 million drinking water wells spread across 7038 administrative blocks between 2010 and 2017 in India. An average 8% of the studied blocks were found affected by elevated groundwater nitrate (> 45 mg/L). Depth-dependent trend demonstrated that nitrate concentrations were about 14% higher in shallow water wells (≤ 35 m) than deep wells (>35 m). The overall temporal trend of groundwater nitrate concentration was decreasing slightly nationwide in the study period. The correlation tests and causality test results indicated that the spatial distribution of groundwater nitrate was significantly associated with agricultural N-fertilizer usage, whereas the decreasing temporal trend corresponded with the overall reduced N-fertilizer usage during the study period. Spatial autocorrelation analysis identified the clustering of high nitrate areas in central, north, and southern India, specifically in areas with higher fertilizer usage. We estimate about 71 million Indians possibly exposed to elevated groundwater nitrate concentrations and the majority of them reside in rural areas. Thus, this study provides the previously unrecognized, wide-scale, anthropogenic, diffused groundwater nitrate contamination across India. 1. Introduction In recent decades, access to safe water to society is challenging due to emerging water-quality-related issues. Due to growing shortages and apprehension of microbiological contaminants in surface water sources, groundwater faces increasing stress to cope with agricultural, industrial, and drinking water requirements worldwide. At least half of the global population uses groundwater for drinking (World Water Assessment Programme (WWAP), 2012). India relies on groundwater to meet 85% of its rural-population drinking water demand and 60% agricultural water requirements (Bank, 2010). Nevertheless, anthropogenic activities like overexploitation (Daskalaki and Voudouris, 2008; Khezzani and Bouchemal, 2018), application of fertilizers for greater crop yields (Jiang et al, 2009; Zhang et al, 2018), improper sanitation and sewage treatment systems, industrial development (McDonough et al, 2020), and population growth (Sridharan and Nathan, 2017) have caused deterioration of groundwater resources in both quantity and quality. Nitrate is considered as the most pervasive chemical contaminant found in groundwater (Past´en-Zapata et al, 2014; Spalding and Exner, 1993) and encounters of elevated groundwater nitrate are evident around the globe. Various anthropogenic and natural processes can introduce nitrate in groundwater like the application of nitrogen (N) fertilizers (Kim et al., 2015; Re et al, 2017; Shalev et al, 2015; Zhang et al, 2020), and animal manure (Torres-Martínez et al, 2020; Widory et al, 2005), usage of sewage effluent in irrigation (Buvaneshwari et al, 2017; Liu et al, 2006), leaky urban sewage systems (Karunanidhi et al., 2020; Lapworth et al, 2017) and microbial nitrification process (Bhanja et al, 2019b). Elevated nitrate concentration in groundwater is a major environmental concern around the world, particularly for shallow aquifers underneath agricultural areas with excessive application of N fertilizers (Nolan et al, 2018; Zhang et al, 2018). Large areal extents dominated by agricultural activities in the north and northwest parts of China (Chen et al, 2018; Chen et al, 2017; Gu et al, 2013; Qian et al, 2020) and the central valley plains, central California, Pennsylvania Piedmont and eastern coastal plains in the United States (Chaudhuri and Ale, 2014; Pennino et al, 2020) face elevated groundwater nitrate problems. Groundwater nitrate contamination is also observed in the United Kingdom (Macdonald et al, 2018), Germany (Steege et al, 2001), Denmark (Hansen et al, 2019), the Mekong delta of Vietnam (Tran et al, 2020) and in parts of Africa (Lapworth et al, 2017; Ouedraogo et al, 2019). In India, the economy is mostly dominated by agriculture, and after the green revolution in 1960, agriculture turned into an industrial system (Duttagupta et al, 2018). During this period, application of modern technologies, like the intensive usage of cheaper synthetic fertilizers, had increased many folds to escalate the crop yield (Kumar et al, 2017; Murgai et al, 2001). But the resultant high nitrate levels degrade groundwater quality, and ingestion of such contaminated groundwater poses fatal human health risks (Ahada and Suthar, 2018; Brender et al, 2013; Fan et al, 1987; van Maanen et al, 1994; Weyer et al, 2001). Therefore, it is vital to understand the occurrence of nitrate in groundwater in India. A tortilla is a thin, circular unleavened flatbread, originally made from corn (maize) and now also made of wheat flour. The corn tortilla is a staple food in most of Mexico and Central America, while the flour tortilla is typical of Northern Mexican and Mexican-American cuisine. The tortilla has become popular across the world. Corn tortillas are made by treating corn with limewater, a process known as nixtamalization, forming a dough known as masa, which is baked on a griddle. Flour tortillas are made of refined wheat flour, water, and shortening, and are generally larger than corn tortillas. Both types are commonly industrially produced, with corn tortillas usually using a dehydrated form of masa called masa harina. Tortillas are soft but quickly become stale. They are high in calories but lack essential nutrients. Fresh tortillas can be used to carry various ingredients, forming dishes such as the taco, burrito, enchilada, and quesadilla. They may instead be used as a spoon to pick up accompanying food. Other uses of tortillas include fried products such as tostadas and tortilla chips and dishes such as tortilla soup. Tortillas were first made by ancient peoples of Mesoamerica, where corn was an important crop. Corn tortillas became a cornerstone of Mesoamerican cuisine as complex societies formed, including the Oaxaca Valley and the Aztec civilization. Tortillas also spread to the Maya civilization. After the 16th-century Spanish conquest of Mexico, corn tortillas remained popular among indigenous communities. Flour tortillas were invented after the Spanish introduced wheat to Mexico, becoming common among settlers of Northern Mexico. The flour tortilla remained popular in parts of Mexico that became part of the United States, including Texas and California. Mass-produced tortillas became common in the 1950s, using tortilla machines and masa harina. Tortillas became common globally in the early 21st century. The tortilla is the most consumed food in Mexican and Central American cuisine, as well as a national symbol of Mexico. Rural indigenous communities of Mexico frequently prepare corn tortillas at home, while the urban population purchases tortillas from bakeries known as tortillerias or from supermarkets. Tortillas are also common in the United States due to Hispanic influence. Mexican food establishments and manufacturers such as Gruma have made tortillas a global industry."),
    },
)   


DATASETS = sorted({doc["dataset"] for doc in DOCUMENTS})

