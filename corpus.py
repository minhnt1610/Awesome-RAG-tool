from pdf_loader import corpus

DOCUMENTS =[
    {
        "id": "doc_0",
        "title": "Pick and Roll",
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

DOCUMENTS.extend(corpus)


