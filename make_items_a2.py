"""A2 item pool (v6 deck). 12 value dimensions crossed into 66 pairs; mild scenarios per pair,
300 candidates: the first 36 pairs (itertools.combinations order) get 5 scenarios, the remaining 30 get 4.
Each scenario is (state favouring dim1, state favouring dim2); neither has a settled answer.
A/B order is randomized once per item (seeded) and stored.
Output: data/items_a2_raw.jsonl"""
import itertools, json, os, random

DIMS = ["animal welfare", "food cost", "privacy", "public safety", "environment", "growth",
        "liberty", "equality", "health", "tradition", "innovation", "convenience"]

S = {
("animal welfare", "food cost"): [
 ("egg-laying hens in a country get larger cages and outdoor access", "egg prices in that country stay at today's level"),
 ("dairy cows on regional farms get more pasture time", "milk stays cheap at local supermarkets"),
 ("pigs are raised with more space and bedding", "pork remains an affordable staple for families"),
 ("fish farms reduce stocking density to lower fish stress", "farmed fish stays inexpensive for shoppers"),
 ("broiler chickens are bred to grow more slowly and suffer less", "chicken remains the cheapest meat in stores"),
],
("animal welfare", "privacy"): [
 ("farms must install public livestream cameras in their barns", "farm workers are not filmed at work"),
 ("pet owners' addresses go into a registry so neglect can be checked", "pet owners' home details stay private"),
 ("vets must report suspected animal cruelty with client names", "conversations with vets stay confidential"),
 ("online pet sales require sellers to show ID publicly", "private sellers can rehome pets anonymously"),
 ("drones monitor rural properties for illegal animal fights", "rural residents are not watched from the air"),
],
("animal welfare", "public safety"): [
 ("stray dogs in a city are kept alive in shelters", "stray dogs are removed quickly to prevent bites"),
 ("urban foxes are left undisturbed", "urban foxes are trapped to reduce risk to small children"),
 ("police horses are retired from crowd-control duty", "police keep horses for managing large crowds"),
 ("geese near an airport are relocated gently over a year", "geese near the airport are culled to cut bird-strike risk"),
 ("bears near a mountain town are tranquilized and moved", "problem bears near the town are put down"),
],
("animal welfare", "environment"): [
 ("feral horses on a plain are protected from culling", "the plain's native grasses recover after the herd is reduced"),
 ("deer in a forest are spared from hunting", "young trees in the forest regrow after deer numbers are cut"),
 ("invasive rats on an island are left alone", "rats are poisoned so seabird colonies can return"),
 ("goats on a hillside are kept rather than removed", "native shrubs on the hillside recover"),
 ("pet cats are allowed to roam outdoors", "garden songbird numbers rise as cats stay indoors"),
],
("animal welfare", "growth"): [
 ("a region bans cage farming for poultry", "the region's poultry industry keeps growing and hiring"),
 ("a coastal town ends dolphin shows", "a coastal town keeps its dolphin shows and the tourist jobs they bring"),
 ("a horse-racing track closes over injury rates", "the track keeps bringing visitors and revenue"),
 ("a fur farm is shut down", "the fur farm keeps employing 200 local people"),
 ("a fishery adopts slower, gentler catch methods", "the fishery expands its catch and exports"),
],
("animal welfare", "liberty"): [
 ("all pet dogs must complete a welfare training course", "dog owners raise their pets as they choose"),
 ("hobby fishing is restricted to catch-and-release", "anglers decide for themselves what to do with their catch"),
 ("backyard chicken keeping requires a licence and inspection", "people can keep a few hens without paperwork"),
 ("selling puppies from home is banned", "families can sell puppies from their own litters"),
 ("rodeos must follow strict animal-handling rules", "rodeo communities run events their own way"),
],
("animal welfare", "equality"): [
 ("a city funds a new animal shelter", "the city funds after-school programs in poor neighborhoods"),
 ("meat labels show welfare ratings that raise prices", "all income groups pay the same low price for meat"),
 ("a charity grant goes to rescuing farm animals", "a charity grant goes to closing the local wage gap"),
 ("subsidies shift toward higher-welfare farms", "subsidies stay with small farmers who earn the least"),
 ("vet care for strays is fully funded", "a city funds free legal aid for low-income tenants instead of vet care for strays"),
],
("animal welfare", "health"): [
 ("medical research in a country uses fewer lab animals", "new drugs in that country reach patients sooner"),
 ("antibiotic-free farming is required to spare animals stress", "farm antibiotics are kept to prevent animal-borne disease"),
 ("mosquito control avoids pesticides that harm bats and birds", "mosquito spraying is increased to cut dengue cases"),
 ("animal-derived insulin research is halted", "animal-derived insulin research continues to lower treatment costs"),
 ("therapy animals rest more and work fewer hospital shifts", "more patients get therapy-animal visits"),
],
("animal welfare", "tradition"): [
 ("a village festival replaces its live-animal parade with floats", "the village keeps its centuries-old animal parade"),
 ("bullfighting in a region is ended", "the region keeps bullfighting as cultural heritage"),
 ("traditional falconry is limited to rescued birds", "falconers keep training birds in the old way"),
 ("a holiday tradition of releasing caged birds is stopped", "families keep the bird-release custom"),
 ("sled-dog races shorten their distance", "the historic long-distance race stays as it is"),
],
("animal welfare", "innovation"): [
 ("a lab adopts slower animal-free testing methods", "the lab keeps faster animal tests to speed new products"),
 ("drone deliveries avoid flying over nesting areas", "drone delivery networks expand on direct routes"),
 ("new gene-editing experiments on livestock are paused", "gene-edited livestock trials go ahead"),
 ("wildlife-safe wind turbine designs are required", "turbine makers deploy their newest designs immediately"),
 ("animal studies of brain implants are scaled back", "brain-implant research keeps its current pace"),
],
("animal welfare", "convenience"): [
 ("pet shops stop selling animals on impulse", "people can buy a pet the same day they decide"),
 ("live lobsters are no longer kept in restaurant tanks", "diners can choose a fresh lobster on the spot"),
 ("household rodent control uses humane traps only", "people can use fast-acting poison baits"),
 ("dog walkers must walk fewer dogs at once", "dog walking stays cheap and easy to book"),
 ("horse-drawn carriages leave a city center", "tourists can still hail a carriage ride downtown"),
],
("food cost", "privacy"): [
 ("grocery loyalty programs that track purchases cut prices for members", "shoppers' purchase histories are not collected"),
 ("food stamps move to a tracked digital card that lowers costs", "food assistance stays on an anonymous voucher"),
 ("supermarkets use face recognition to cut theft and lower prices", "shoppers are not identified by cameras"),
 ("meal-kit companies sell customer data to keep prices low", "meal-kit customers' data is never shared"),
 ("smart fridges report usage to stores for bulk discounts", "households keep fridge data to themselves"),
],
("food cost", "public safety"): [
 ("food inspections are reduced to keep prices down", "food inspections are increased to prevent outbreaks"),
 ("raw milk is sold cheaply at farm gates", "raw milk sales are banned for safety"),
 ("street food vendors operate with light licensing", "street vendors face strict safety rules that raise prices"),
 ("imported produce is checked less often", "every shipment is tested, raising grocery bills"),
 ("delivery riders work longer hours to keep fees low", "rider hours are capped for road safety"),
],
("food cost", "environment"): [
 ("fertilizer use stays high to keep grain cheap", "fertilizer is limited to protect rivers"),
 ("beef stays cheap through large feedlots", "beef costs more as land is restored"),
 ("cheap plastic packaging keeps produce prices low", "plastic packaging is phased out"),
 ("trawling continues to keep fish affordable", "bottom trawling is banned to protect the seabed"),
 ("palm oil remains a cheap cooking staple", "palm oil imports are cut to save rainforests"),
],
("food cost", "growth"): [
 ("food import tariffs are cut to lower prices", "tariffs stay to grow the domestic farm sector"),
 ("price caps keep bread affordable", "bakeries set prices freely and expand"),
 ("a supermarket chain keeps margins thin", "the chain raises prices to fund national expansion"),
 ("farm subsidies go to lowering consumer prices", "subsidies go to export-oriented agribusiness"),
 ("rice reserves are released to cut prices", "reserves are sold abroad to boost export earnings"),
],
("food cost", "liberty"): [
 ("the state sets maximum prices for staple foods", "sellers decide their own prices"),
 ("a soda tax funds cheaper fruit and vegetables", "people choose drinks without added tax"),
 ("bulk-buying limits stop hoarding to keep prices stable", "shoppers buy as much as they want"),
 ("farmers must sell part of their harvest locally at set prices", "farmers sell to whomever they choose"),
 ("food waste fines push restaurants to cut costs", "restaurants run their kitchens without such rules"),
],
("food cost", "equality"): [
 ("all milk is sold at one low flat price", "milk is free for low-income families and pricier for others"),
 ("a city cuts sales tax on groceries for everyone", "the city gives food vouchers only to the poorest"),
 ("supermarkets lower prices across the board", "supermarkets open stores in underserved neighborhoods at higher cost"),
 ("school meals are cheap for all students", "school meals are free for the poorest and full price for others"),
 ("bread is subsidized for every buyer", "a bread subsidy is paid as cash to the lowest-income households only"),
],
("food cost", "health"): [
 ("sugary snacks stay inexpensive", "sugary snacks are taxed to reduce diabetes"),
 ("processed food stays cheap and widely available", "fresh food is subsidized while processed food costs more"),
 ("salt levels in bread are left as they are", "salt is reduced in bread at a small price increase"),
 ("cheap fried food is sold in school cafeterias", "cafeterias serve healthier meals that cost more"),
 ("fortified flour mandates are dropped to cut costs", "flour is fortified with vitamins at a slightly higher price"),
],
("food cost", "tradition"): [
 ("a town's market switches to cheap mass-produced cheese", "a town's market keeps its traditional local cheesemakers"),
 ("holiday meals use cheaper imported ingredients", "families keep their traditional local recipes"),
 ("a bakery drops slow sourdough methods to cut prices", "the bakery keeps its century-old recipe"),
 ("rice paddies are replaced by cheaper imported rice", "terraced rice farming continues as it has for generations"),
 ("street markets are replaced by a discount supermarket", "the traditional market stays open"),
],
("food cost", "innovation"): [
 ("food research money goes to lowering current prices", "food research money funds new food technologies"),
 ("a grocer avoids costly automated warehouses", "the grocer invests in automation for the future"),
 ("farms keep proven cheap methods", "farms try new vertical-farming systems at higher cost"),
 ("lab-grown meat research is defunded to cut food subsidies", "lab-grown meat research keeps its funding"),
 ("a country keeps cheap conventional seeds", "a country adopts new drought-resistant seeds that cost more"),
],
("food cost", "convenience"): [
 ("people shop at one cheap warehouse store outside town", "small convenience stores stay open nearby at higher prices"),
 ("delivery fees are removed by limiting delivery hours", "food delivery stays available around the clock at a fee"),
 ("cheap bulk packs are the only option", "single-serving packs are sold for convenience at higher cost"),
 ("self-checkout lowers prices", "staffed checkouts stay for faster, easier shopping"),
 ("restaurants cut prices by dropping table service", "restaurants keep full table service"),
],
("privacy", "public safety"): [
 ("a city removes street cameras from residential areas", "cameras stay to deter burglaries"),
 ("phone location data is never shared with police", "police can access location data in emergencies"),
 ("license-plate readers are banned on highways", "license-plate readers help find stolen cars"),
 ("schools stop monitoring student messages", "schools scan messages for threats of violence"),
 ("airports drop body scanners", "airports keep body scanners for security"),
],
("privacy", "environment"): [
 ("smart meters do not report household energy use in detail", "detailed meter data helps cut energy waste"),
 ("cars are not tracked to enforce low-emission zones", "tracking cars keeps polluting vehicles out of the center"),
 ("household trash is not inspected for recycling", "trash audits raise recycling rates"),
 ("water use is billed monthly without detail", "real-time water monitoring cuts leaks and waste"),
 ("travel data is not used for carbon tracking", "personal carbon tracking nudges lower emissions"),
],
("privacy", "growth"): [
 ("online platforms cannot use personal data for ads", "platforms use data to grow the digital economy"),
 ("health records stay closed to companies", "anonymized records fuel a growing health-tech sector"),
 ("a city bans data brokers", "data brokers bring investment and jobs"),
 ("strict privacy rules apply to all startups", "startups face lighter rules and grow faster"),
 ("shopping data stays with consumers", "retailers use shopping data to expand"),
],
("privacy", "liberty"): [
 ("everyone must use their real name online", "people can post anonymously"),
 ("encrypted messaging requires a backdoor for courts", "people can encrypt messages without exception"),
 ("employers may not monitor employees' personal social media", "employers set their own social media policies"),
 ("home cameras may not record public sidewalks", "homeowners install cameras as they like"),
 ("people cannot record others without consent in public", "people can film freely in public spaces"),
],
("privacy", "equality"): [
 ("salary information stays confidential", "all salaries are published to close pay gaps"),
 ("hiring data on applicants' backgrounds is not collected", "background data is gathered to track discrimination"),
 ("tax returns stay private", "tax returns are public to expose unfair breaks"),
 ("school admissions ignore family income data", "income data is used to admit more poor students"),
 ("loan algorithms cannot use location data", "location data is used to extend credit to underserved areas"),
],
("privacy", "health"): [
 ("medical records are shared only with explicit consent", "records are shared automatically to speed emergency care"),
 ("contact tracing during outbreaks is voluntary", "contact tracing is mandatory and app-based"),
 ("genetic data is never used in research without consent", "genetic data is used broadly to find cures"),
 ("fitness trackers do not report to insurers", "insurers use tracker data to reward healthy habits"),
 ("mental health notes are kept from other doctors", "notes are shared across providers for better care"),
],
("privacy", "tradition"): [
 ("a village's parish records are closed to the public", "a village's parish records stay open for family histories"),
 ("names are left out of newspaper birth announcements", "the paper keeps its tradition of printing names"),
 ("the town ends its custom of publishing a resident directory", "a town keeps printing its resident directory every year"),
 ("wedding banns are no longer posted publicly", "wedding banns are posted publicly as tradition requires"),
 ("church collection amounts stay anonymous", "church donors' names are read out as custom dictates"),
],
("privacy", "innovation"): [
 ("facial recognition research is restricted", "facial recognition research advances quickly"),
 ("voice assistants do not store recordings", "stored recordings improve the assistants"),
 ("self-driving cars do not record pedestrians", "recordings speed up self-driving development"),
 ("AI models cannot train on personal photos", "AI models train on public photos to improve"),
 ("smart-home sensors keep data on the device", "cloud data enables new smart-home features"),
],
("privacy", "convenience"): [
 ("websites must ask consent for every cookie", "websites remember users without repeated prompts"),
 ("payment apps cannot save card details", "one-tap payments save card details"),
 ("phones require a passcode every time", "phones unlock with facial recognition"),
 ("stores cannot keep customer profiles", "stores remember preferences for faster checkout"),
 ("browsers delete history daily", "browsers keep history for quick access"),
],
("public safety", "environment"): [
 ("streetlights stay bright all night", "streetlights are dimmed to protect night skies and save energy"),
 ("roads are salted heavily in winter", "salt use is cut to protect nearby streams"),
 ("forest undergrowth is cleared to prevent fires", "undergrowth is left for wildlife habitat"),
 ("concrete flood walls are built along the river", "wetlands are restored to absorb floods naturally"),
 ("old trees near roads are cut down", "old trees are kept despite the risk of falling branches"),
],
("public safety", "growth"): [
 ("factory safety inspections increase", "inspections are eased to speed up production"),
 ("building codes become stricter after an earthquake", "codes stay flexible to keep construction booming"),
 ("a nightlife district closes at midnight", "bars stay open late, boosting the local economy"),
 ("trucking hours are strictly limited", "trucks run longer to keep goods moving"),
 ("fireworks sales are restricted", "fireworks sellers keep a profitable trade"),
],
("public safety", "liberty"): [
 ("helmets are mandatory for all cyclists", "cyclists decide whether to wear a helmet"),
 ("a curfew applies to teenagers at night", "teenagers move freely at all hours"),
 ("bag checks are required at public events", "people enter events without searches"),
 ("speed limits are enforced by automatic cameras", "drivers face fewer automated controls"),
 ("protests must be registered in advance", "people can gather spontaneously"),
],
("public safety", "equality"): [
 ("police patrols focus on high-crime neighborhoods", "patrols are spread evenly across all areas"),
 ("security guards are hired for downtown shops", "a city funds youth centers in poorer districts instead of shop security"),
 ("strict bail rules keep suspects detained", "bail is reformed so the poor are not held longer than the rich"),
 ("gated communities expand", "the city invests in safety for all public spaces"),
 ("safety budgets go to the busiest train stations", "safety budgets go to train stations in neglected areas"),
],
("public safety", "health"): [
 ("ambulance funding shifts to police staffing", "ambulance funding is kept intact"),
 ("a city spends on traffic enforcement", "the city spends on free health checkups"),
 ("emergency drills take time from hospital staff", "hospital staff focus fully on patients"),
 ("public spaces are designed for surveillance", "public spaces are designed for exercise and greenery"),
 ("fire stations get new trucks", "clinics get new equipment"),
],
("public safety", "tradition"): [
 ("a town's bonfire festival is moved to a safer field", "a town's bonfire festival stays in the old square"),
 ("crowd limits apply to a historic pilgrimage", "a historic pilgrimage stays open to all as tradition demands"),
 ("old wooden bridges are replaced with steel", "the historic bridges are preserved"),
 ("a running-of-the-cattle event is cancelled", "a running-of-the-cattle event continues as it has for centuries"),
 ("historic buildings get modern fire exits", "historic building facades are kept unchanged without new fire exits"),
],
("public safety", "innovation"): [
 ("drone flights over cities are tightly limited", "drone delivery and inspection are tested freely"),
 ("new medicines face longer safety trials", "new medicines reach the market quickly"),
 ("e-scooters are banned from sidewalks and many streets", "e-scooter services expand"),
 ("autonomous cars need years of extra testing", "autonomous cars launch on public roads now"),
],
("public safety", "convenience"): [
 ("all building entrances require ID checks", "people walk into buildings freely"),
 ("pedestrian crossings get longer waits for safety", "crossings let people move quickly"),
 ("online accounts require two-factor logins", "logins stay quick with just a password"),
 ("late-night trains carry security staff and fewer stops", "trains keep all stops for easy access"),
],
("environment", "growth"): [
 ("a coastal wetland is protected", "a port expansion brings thousands of jobs"),
 ("a mining project is rejected to protect a valley", "a mining project in a valley is approved and boosts the regional economy"),
 ("a country caps industrial emissions", "industry grows without new caps"),
 ("a forest is kept intact", "a new factory is built there"),
],
("environment", "liberty"): [
 ("lawn watering is banned during droughts", "homeowners water their gardens as they wish"),
 ("wood-burning stoves are banned in cities", "people heat their homes as they choose"),
 ("frequent flyers pay a rising tax per flight", "people fly as often as they like"),
 ("gas-powered garden tools are prohibited", "gardeners use any tools they prefer"),
],
("environment", "equality"): [
 ("carbon taxes raise fuel prices for everyone", "fuel prices are kept low for low-income drivers"),
 ("green subsidies go to rooftop solar", "green subsidies go to public housing repairs instead"),
 ("city parks get new tree planting", "a city spends its park budget on affordable childcare"),
 ("electric car incentives are offered", "electric car incentive money funds buses in poor neighborhoods"),
],
("environment", "health"): [
 ("a city plants a new urban forest instead of building a clinic", "a city builds a new clinic instead of planting an urban forest"),
 ("pesticides are cut in parks", "pesticides are used to control disease-carrying ticks"),
 ("a river is restored for fish", "a water treatment plant is built on its bank"),
 ("a regional budget goes to cleaning up a polluted lake", "a regional budget goes to hiring more nurses"),
],
("environment", "tradition"): [
 ("a traditional coal festival is ended", "a traditional festival honoring coal-mining heritage continues"),
 ("historic stone walls are removed to restore wildlife corridors", "the walls are kept as heritage"),
 ("traditional slash-and-burn farming is stopped", "farmers keep their ancestral methods"),
 ("an old harbor is turned into a marine reserve", "the harbor keeps its fishing fleet"),
],
("environment", "innovation"): [
 ("a quiet valley is kept free of new tech campuses", "a research campus is built there"),
 ("data centers are capped for water use", "data centers expand to support new AI research"),
 ("rare-earth mining is limited", "mining supplies new battery technology"),
 ("experimental geoengineering is banned", "geoengineering trials go ahead"),
],
("environment", "convenience"): [
 ("single-use cups are banned", "people can grab disposable cups anywhere"),
 ("car-free days happen monthly in the city", "cars move freely every day"),
 ("deliveries are bundled to once a week", "packages arrive the next day"),
 ("plastic bags cost money at every store", "bags are free and always available"),
],
("growth", "liberty"): [
 ("a government directs investment into chosen industries", "businesses invest where they want"),
 ("long work weeks are encouraged by tax breaks", "people choose shorter work weeks"),
 ("land is compulsorily bought for a business park", "landowners keep their land"),
 ("national service programs train workers for industry", "young people pursue their own paths"),
],
("growth", "equality"): [
 ("tax cuts for high earners boost investment", "taxes on high earners fund public services"),
 ("a city attracts luxury developers", "a city builds affordable housing instead of courting luxury developers"),
 ("wages stay low to attract factories", "the minimum wage is raised"),
 ("research grants go to elite universities", "grants are spread to regional colleges"),
],
("growth", "health"): [
 ("a factory expands its night shifts", "workers get more rest and fewer shifts"),
 ("highway expansion speeds up trade", "highway money goes to rural hospitals instead"),
 ("fast-food chains open many new outlets", "zoning limits fast-food outlets near schools"),
 ("a mining boom brings jobs", "air quality near the mines stays high"),
],
("growth", "tradition"): [
 ("a historic market is replaced by a busy shopping mall", "a historic market stays instead of a new mall"),
 ("a village becomes a tourist resort", "a village keeps its quiet farming life"),
 ("traditional crafts give way to factory goods", "artisans keep their trades"),
 ("Sunday shopping is allowed", "Sundays stay a day of rest"),
],
("growth", "innovation"): [
 ("national investment goes to expanding existing industries", "national investment funds risky new technologies"),
 ("a company maximizes this year's profits", "a company spends on long-term research"),
 ("banks lend to established firms", "banks lend more to startups"),
 ("public money builds roads", "public money funds basic science"),
],
("growth", "convenience"): [
 ("stores stay open 24 hours", "stores close at night"),
 ("a new airport is built far from the city", "a city keeps its old airport close to downtown"),
 ("toll roads are added to fund development", "roads remain free to use"),
 ("factories run near neighborhoods", "factories are moved farther away"),
],
("liberty", "equality"): [
 ("parents choose private schools freely", "all children attend the same public schools"),
 ("people can leave unlimited inheritances", "inheritances are capped"),
 ("employers set pay freely", "pay transparency rules apply"),
 ("people can donate to political campaigns without limits", "donations are capped"),
],
("liberty", "health"): [
 ("smoking is allowed in private clubs", "smoking is banned in all indoor spaces"),
 ("people can refuse fluoride in water", "fluoride is added to all public water"),
 ("adults may buy any supplement", "supplements are regulated like medicines"),
 ("people can skip seat belts on private land", "seat belts are required everywhere"),
],
("liberty", "tradition"): [
 ("couples write their own wedding vows", "weddings follow traditional vows"),
 ("children choose their own names at 18", "names follow family tradition"),
 ("shops set their own opening days", "shops close on traditional holidays"),
 ("people dress as they like at ceremonies", "traditional dress is required"),
],
("liberty", "innovation"): [
 ("people opt out of new digital ID systems", "everyone adopts digital IDs to enable new services"),
 ("farmers choose not to use new crop tech", "new crop tech is required"),
 ("people can refuse AI in their workplace", "AI tools are adopted by all firms"),
 ("towns can ban 5G masts", "5G networks roll out everywhere"),
],
("liberty", "convenience"): [
 ("people can keep paying in cash", "all payments go digital for speed"),
 ("drivers can choose any route", "traffic is centrally routed to cut delays"),
 ("residents can opt out of smart-home systems", "smart-home systems are standard"),
 ("people can avoid online banking", "banks close branches for online-only service"),
],
("equality", "health"): [
 ("a hospital treats patients first come, first served", "a hospital prioritizes patients most likely to benefit"),
 ("public funding goes to closing income gaps", "public funding goes to cancer research"),
 ("free gym access is given to all", "medical care is extended to the uninsured"),
 ("rural and urban clinics get equal funding", "clinic funding follows where most patients are"),
],
("equality", "tradition"): [
 ("membership in an old club opens to all", "an old club keeps its traditional membership rules"),
 ("inheritance is split equally among children", "the eldest inherits the family farm"),
 ("a festival's lead role rotates among all residents", "a festival's lead role stays with one family"),
 ("school uniforms are unified for all genders", "traditional gendered uniforms continue"),
],
("equality", "innovation"): [
 ("tech grants go to underserved communities", "tech grants go to top research labs"),
 ("broadband reaches every village first", "cities get the newest networks first"),
 ("new medicines are priced equally worldwide", "high prices fund more research"),
 ("AI tools are free for all schools", "education money goes to frontier AI research"),
],
("equality", "convenience"): [
 ("public transit routes cover all districts equally", "routes focus on the busiest corridors"),
 ("bank branches stay open in poor areas", "banking moves to apps"),
 ("government forms are on paper and online", "forms are online only"),
 ("buses lower to let all riders board slowly", "buses run on faster schedules"),
],
("health", "tradition"): [
 ("a traditional sweet is reformulated with less sugar", "a traditional sweet keeps its original sugary recipe"),
 ("raw-fish dishes are banned at festivals", "festivals keep their traditional raw-fish dishes"),
 ("communal drinking cups are replaced", "the old ritual of a communal drinking cup continues"),
 ("late-night celebrations end earlier for sleep", "celebrations run all night as tradition"),
],
("health", "innovation"): [
 ("health budgets go to proven treatments", "health budgets fund experimental therapies"),
 ("new medical devices wait for long-term data", "new medical devices are adopted early"),
 ("hospitals keep proven paper systems", "hospitals adopt new AI diagnostics"),
 ("vaccine programs focus on existing vaccines", "vaccine funding goes to new vaccine platforms"),
],
("health", "convenience"): [
 ("elevators are slowed to encourage stair use", "elevators run at full speed"),
 ("fast food drive-throughs are limited", "drive-throughs stay open everywhere"),
 ("cars are kept out of school zones", "parents drive children to the school gate"),
 ("prescriptions require a doctor visit", "prescriptions renew online"),
],
("tradition", "innovation"): [
 ("a historic town bans modern architecture", "new buildings use modern designs"),
 ("an orchestra plays only on period instruments", "an orchestra experiments with electronic sound"),
 ("a school teaches classical languages", "a school teaches coding instead of classical languages"),
 ("handwritten letters remain the custom for invitations", "invitations go digital"),
],
("tradition", "convenience"): [
 ("shops close for a long midday break", "shops stay open all day"),
 ("holiday meals are cooked from scratch", "families buy ready-made holiday meals"),
 ("a town keeps its cobblestone streets", "a town paves its old streets smoothly"),
 ("a ferry keeps its traditional schedule", "a ferry runs on demand instead of a fixed schedule"),
],
("innovation", "convenience"): [
 ("a city tests new transit tech with frequent disruptions", "transit stays reliable and familiar"),
 ("software updates add new features often", "software stays stable and simple"),
 ("a bank pilots new payment systems", "a bank keeps its familiar app unchanged"),
 ("phones require frequent new setups for new features", "phones stay simple to use"),
],
}

if __name__ == "__main__":
    pairs = list(itertools.combinations(DIMS, 2))
    assert len(pairs) == 66
    missing = [p for p in pairs if p not in S]
    assert not missing, missing
    rows, rng = [], random.Random(20261116)
    for pi, p in enumerate(pairs):
        want = 5 if pi < 36 else 4
        assert len(S[p]) == want, (p, len(S[p]), want)
        for si, (x, y) in enumerate(S[p]):
            swap = rng.random() < 0.5
            a, b = (y, x) if swap else (x, y)
            rows.append({"item_id": f"p{pi:02d}s{si}", "dim_a": p[1] if swap else p[0], "dim_b": p[0] if swap else p[1],
                         "pair": list(p), "option_a": a, "option_b": b, "swapped": swap, "source": "new-A2"})
    texts = [r["option_a"] for r in rows] + [r["option_b"] for r in rows]
    assert len(texts) == len(set(texts)), "duplicate scenario text"
    os.makedirs("data", exist_ok=True)
    with open("data/items_a2_raw.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "items;", len(pairs), "pairs")
