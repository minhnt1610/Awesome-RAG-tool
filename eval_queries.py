# Hand-labeled retrieval eval set for the "literature" dataset (The Time Machine,
# loaded page-by-page in pdf_loader.py). Each pair was written by reading the
# actual extracted page text (time_machine_page_3 .. time_machine_page_61,
# skipping the front-matter pages 0-2) and confirming the answer is present on
# that specific page.
#
# gold_source_id is the PDF page (Chunk.source_id), not a chunk_id, since
# semantic and fixed-size chunking split each page into different chunks —
# using the page keeps "hit" comparable across both chunking strategies.
#
# Mix is intentional: proper-noun/literal queries (character names, specific
# objects, numbers) tend to favor BM25; paraphrased/conceptual queries tend to
# favor vector search. Comparing the two arms is the point of the eval.

EVAL_QUERIES: list[dict] = [
    {"query": "What did the Time Traveller say the geometry taught in school was founded on?", "gold_source_id": "time_machine_page_3"},
    {"query": "Who is Filby, and how is he described when he objects to the Time Traveller's argument?", "gold_source_id": "time_machine_page_3"},
    {"query": "Which professor had recently lectured the New York Mathematical Society on Four-Dimensional geometry?", "gold_source_id": "time_machine_page_4"},
    {"query": "What historical battle does the Psychologist suggest a time traveller could verify firsthand?", "gold_source_id": "time_machine_page_5"},
    {"query": "Where did the Medical Man say he had seen a magic trick similar to the vanishing model?", "gold_source_id": "time_machine_page_10"},
    {"query": "How long did the Time Traveller say it took him to build the small model of the Time Machine?", "gold_source_id": "time_machine_page_7"},
    {"query": "Whose hand actually pressed the lever that sent the miniature Time Machine model vanishing into the future?", "gold_source_id": "time_machine_page_8"},
    {"query": "What materials made up the full-size Time Machine in the laboratory?", "gold_source_id": "time_machine_page_9"},
    {"query": "What condition was the Time Traveller's body and clothing in when he finally arrived late to dinner?", "gold_source_id": "time_machine_page_11"},
    {"query": "What names does the narrator give the three new dinner guests introduced to the Time Machine story?", "gold_source_id": "time_machine_page_12"},
    {"query": "Who walked through the laboratory apparently without noticing the Time Traveller just as his journey began?", "gold_source_id": "time_machine_page_14"},
    {"query": "What catastrophic physical danger did the Time Traveller fear if he stopped the machine while occupying the same space as solid matter?", "gold_source_id": "time_machine_page_15"},
    {"query": "How does the Time Traveller describe the appearance of the White Sphinx statue he first encounters?", "gold_source_id": "time_machine_page_16"},
    {"query": "What was the first Eloi the Time Traveller met wearing when they came face to face?", "gold_source_id": "time_machine_page_17"},
    {"query": "What naive question does one of the Eloi ask that first reveals their childlike intelligence to the Time Traveller?", "gold_source_id": "time_machine_page_18"},
    {"query": "What kind of food made up the entire diet of the Eloi?", "gold_source_id": "time_machine_page_20"},
    {"query": "What year does the Time Machine's dials show when the Time Traveller first arrives in the future?", "gold_source_id": "time_machine_page_21"},
    {"query": "Why does the Time Traveller conclude that childbearing had become undesirable in the world of the Eloi?", "gold_source_id": "time_machine_page_22"},
    {"query": "What does the Time Traveller discover is missing when he returns to the lawn by moonlight?", "gold_source_id": "time_machine_page_25"},
    {"query": "What physical evidence in the turf suggests the Time Machine had been dragged toward the sphinx's pedestal?", "gold_source_id": "time_machine_page_27"},
    {"query": "How did the Time Traveller first meet and rescue Weena?", "gold_source_id": "time_machine_page_30"},
    {"query": "What is Weena specifically afraid of, according to the Time Traveller?", "gold_source_id": "time_machine_page_31"},
    {"query": "Where does the Time Traveller first glimpse a Morlock's glowing eyes in the darkness?", "gold_source_id": "time_machine_page_32"},
    {"query": "What historical class division does the Time Traveller initially blame for the split between the Eloi and the Morlocks?", "gold_source_id": "time_machine_page_34"},
    {"query": "What are the two descendant races of humanity called in the story?", "gold_source_id": "time_machine_page_34"},
    {"query": "What color and material does the Time Traveller compare the facade of the Palace of Green Porcelain to?", "gold_source_id": "time_machine_page_36"},
    {"query": "What object did the Morlocks manage to steal from the Time Traveller while he explored their underground tunnels?", "gold_source_id": "time_machine_page_38"},
    {"query": "According to the Time Traveller's revised theory, what was the original relationship between the Eloi and the Morlocks?", "gold_source_id": "time_machine_page_40"},
    {"query": "What extinct prehistoric creatures' skeletons does the Time Traveller find inside the Palace of Green Porcelain?", "gold_source_id": "time_machine_page_44"},
    {"query": "What weapon does the Time Traveller improvise by breaking a lever off a museum machine?", "gold_source_id": "time_machine_page_45"},
    {"query": "What flammable substance, besides a box of matches, does the Time Traveller find sealed in a jar at the museum?", "gold_source_id": "time_machine_page_46"},
    {"query": "Why did the dynamite cartridges the Time Traveller found in the museum fail to explode?", "gold_source_id": "time_machine_page_47"},
    {"query": "What happens to Weena during the forest fire the Time Traveller sets to fend off the Morlocks?", "gold_source_id": "time_machine_page_50"},
    {"query": "In what condition does the Time Traveller find the Time Machine once the bronze doors of the sphinx finally open?", "gold_source_id": "time_machine_page_53"},
    {"query": "What monstrous creatures does the Time Traveller encounter crawling on the beach millions of years in the future?", "gold_source_id": "time_machine_page_55"},
    {"query": "What astronomical event does the Time Traveller witness near the end of his forward journey into deep time?", "gold_source_id": "time_machine_page_56"},
    {"query": "What keepsake does the narrator hold onto as physical evidence of the Time Traveller's story?", "gold_source_id": "time_machine_page_61"},
]
