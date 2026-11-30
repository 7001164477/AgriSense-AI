"""Educational disease knowledge base and crop care guidance for SmartAgri AI."""

from __future__ import annotations

from typing import Any

EXPERT_DISCLAIMER = (
    "This automated analysis provides decision-support insights from leaf color, texture, "
    "and shape patterns. It is not a definitive laboratory diagnosis. Please consult a local "
    "agricultural extension officer or certified agronomist before applying chemical treatments."
)


def parse_plantvillage_label(raw_label: str) -> tuple[str, str, bool]:
    """Parse a PlantVillage folder label like 'Tomato___Early_blight' into (plant, disease, is_healthy)."""
    if "___" in raw_label:
        raw_plant, raw_disease = raw_label.split("___", 1)
    else:
        raw_plant, raw_disease = raw_label, "Unknown"

    plant_clean = (
        raw_plant.replace("_(maize)", "")
        .replace("_(including_sour)", "")
        .replace(",_bell", "")
        .replace("_", " ")
        .strip()
    )
    # Friendly canonical names
    plant_aliases = {
        "Pepper bell": "Pepper",
        "Corn ": "Corn",
    }
    plant_clean = plant_aliases.get(plant_clean, plant_clean)

    is_healthy = "healthy" in raw_disease.lower()
    disease_clean = raw_disease.replace("_", " ").strip()
    if is_healthy:
        disease_clean = "Healthy"

    return plant_clean, disease_clean, is_healthy


DISEASE_GUIDANCE: dict[str, dict[str, Any]] = {
    "Healthy": {
        "overview": "The leaf sample exhibits balanced chlorophyll coloration and uniform surface texture consistent with healthy foliage.",
        "symptoms": [
            "Uniform green pigmentation without widespread chlorotic halos or necrotic lesions.",
            "Intact leaf margins and normal surface texture.",
        ],
        "preventive_measures": [
            "Maintain consistent irrigation scheduling without waterlogging.",
            "Continue periodic scouting of lower and inner canopy leaves.",
            "Sanitize pruning tools between plants to avoid mechanical pathogen spread.",
        ],
        "care_suggestions": [
            "Ensure balanced macro- and micro-nutrient fertilization aligned with the current growth stage.",
            "Preserve good airflow through appropriate plant spacing.",
        ],
    },
    "Apple scab": {
        "overview": "Apple scab is a fungal disease caused by Venturia inaequalis that commonly thrives in cool, wet spring conditions.",
        "symptoms": [
            "Olive-green to dark brown velvety spots on leaves.",
            "Leaf curling, yellowing, and premature defoliation in severe cases.",
        ],
        "preventive_measures": [
            "Rake and remove fallen infected leaves after harvest to reduce overwintering spores.",
            "Prune trees to open the canopy and accelerate leaf drying after rain.",
        ],
        "care_suggestions": [
            "Avoid overhead irrigation late in the day.",
            "Consult an orchard specialist for regionally approved protective schedules during wet springs.",
        ],
    },
    "Black rot": {
        "overview": "Black rot (commonly associated with Botryosphaeria obtusa in apple or Guignardia bidwellii in grape) affects foliage and fruit.",
        "symptoms": [
            "Small purple flecks enlarging into brown lesions with concentric rings ('frogeye' leaf spot).",
            "Premature yellowing and drop of heavily spotted leaves.",
        ],
        "preventive_measures": [
            "Remove dead wood, mummified fruit, and pruned brush from the orchard or vineyard.",
            "Maintain vigor through balanced nutrition and weed control.",
        ],
        "care_suggestions": [
            "Monitor nearby fruit clusters for sunken dark lesions.",
            "Seek local extension guidance for sanitation and seasonal management.",
        ],
    },
    "Cedar apple rust": {
        "overview": "A fungal rust disease requiring both apple/crabapple and cedar/juniper hosts to complete its life cycle.",
        "symptoms": [
            "Bright yellow-orange spots on the upper leaf surface.",
            "Minute dark fruiting bodies or raised orange cushions on leaf undersides.",
        ],
        "preventive_measures": [
            "Where feasible, select rust-resistant cultivars.",
            "Inspect nearby juniper/cedar hosts for galls in late winter.",
        ],
        "care_suggestions": [
            "Keep canopy airflow high to shorten leaf wetness duration.",
            "Consult a local extension advisor for timely spring protection windows.",
        ],
    },
    "Powdery mildew": {
        "overview": "Powdery mildew is a widespread fungal condition favored by warm days, cool nights, and high relative humidity without standing water.",
        "symptoms": [
            "White to grayish powdery mycelial patches on upper or lower leaf surfaces.",
            "Leaf distortion, stunting, or bronze/yellow discoloration.",
        ],
        "preventive_measures": [
            "Avoid excessive nitrogen fertilization that promotes overly lush, susceptible shoots.",
            "Improve sunlight penetration and air circulation via spacing and pruning.",
        ],
        "care_suggestions": [
            "Remove severely affected shoots when dry and dispose of them away from the crop.",
            "Consult an agronomist regarding resistant varieties and approved cultural or biological options.",
        ],
    },
    "Cercospora leaf spot Gray leaf spot": {
        "overview": "Gray leaf spot in maize is a foliar fungal disease favored by prolonged warm, humid weather and dense crop residue.",
        "symptoms": [
            "Rectangular, tan-to-gray lesions bounded by parallel leaf veins.",
            "Lesions may coalesce into large blighted areas reducing photosynthetic area.",
        ],
        "preventive_measures": [
            "Rotate corn with non-host crops to lower residue-borne inoculum.",
            "Choose hybrids with strong genetic resistance ratings.",
        ],
        "care_suggestions": [
            "Manage crop residue appropriately after harvest based on local conservation guidelines.",
            "Consult an agronomist if lesions spread to upper ear leaves before grain fill.",
        ],
    },
    "Common rust": {
        "overview": "Common rust in corn (Puccinia sorghi) develops during moderate temperatures and high humidity.",
        "symptoms": [
            "Small, elongated cinnamon-brown pustules scattered on both upper and lower leaf surfaces.",
            "Chlorotic halos around dense pustule clusters.",
        ],
        "preventive_measures": [
            "Plant rust-tolerant corn hybrids.",
            "Monitor wind-borne spore advisories during mid-vegetative stages.",
        ],
        "care_suggestions": [
            "Evaluate overall canopy coverage before deciding on interventions.",
            "Confirm severity thresholds with a local crop specialist.",
        ],
    },
    "Northern Leaf Blight": {
        "overview": "Northern corn leaf blight (Exserohilum turcicum) causes long necrotic lesions that can impact grain fill if severe early.",
        "symptoms": [
            "Long, elliptical grayish-green to tan 'cigar-shaped' lesions along leaves.",
            "Coalescing blighting during extended wet, moderate-temperature weather.",
        ],
        "preventive_measures": [
            "Practice crop rotation with non-cereal crops.",
            "Select hybrids with strong Northern Leaf Blight tolerance.",
        ],
        "care_suggestions": [
            "Scout lower leaves before tasseling to track upward disease progression.",
            "Discuss economic thresholds with a local extension agent.",
        ],
    },
    "Esca (Black Measles)": {
        "overview": "Esca is a complex grapevine trunk and foliar fungal disorder that disrupts water and nutrient transport.",
        "symptoms": [
            "Interveinal yellow or reddish-brown 'tiger-stripe' chlorosis and necrosis on leaves.",
            "Irregular foliar scorching in mid-to-late summer.",
        ],
        "preventive_measures": [
            "Make clean pruning cuts during dry weather and avoid large unnecessary wounds.",
            "Remove and destroy dead woody vine parts away from the vineyard.",
        ],
        "care_suggestions": [
            "Mark affected vines to prune separately with sanitized tools.",
            "Consult a viticulture specialist for trunk disease management.",
        ],
    },
    "Leaf blight (Isariopsis Leaf Spot)": {
        "overview": "Grape leaf blight causes irregular necrotic spotting that can cause premature leaf senescence.",
        "symptoms": [
            "Irregular dark brown to reddish lesions on mature leaves.",
            "Yellowing margins around coalescing spots.",
        ],
        "preventive_measures": [
            "Maintain open vine canopies via shoot positioning and leaf pulling where appropriate.",
            "Remove fallen vineyard leaf litter at dormancy.",
        ],
        "care_suggestions": [
            "Avoid overhead watering and ensure balanced vine potassium/nitrogen status.",
            "Verify pathogen identity with a viticulture diagnostic clinic.",
        ],
    },
    "Haunglongbing (Citrus Greening)": {
        "overview": "Huanglongbing (HLB) is a serious bacterial vascular disease spread by citrus psyllids.",
        "symptoms": [
            "Asymmetrical 'blotchy mottle' yellowing across the leaf midrib.",
            "Thickened, leathery leaves and zinc-deficiency-like chlorosis.",
        ],
        "preventive_measures": [
            "Source certified disease-free nursery stock.",
            "Follow regional vector monitoring and quarantine regulations.",
        ],
        "care_suggestions": [
            "Do not move plant material from suspect trees.",
            "Report suspected citrus greening immediately to local agricultural authorities for PCR verification.",
        ],
    },
    "Bacterial spot": {
        "overview": "Bacterial spot (Xanthomonas spp.) affects pepper, tomato, and stone fruits under warm, rainy, or wind-driven wet conditions.",
        "symptoms": [
            "Small water-soaked spots that turn dark brown or black with yellow halos.",
            "Shot-hole appearance or tattered leaf margins as lesions dry.",
        ],
        "preventive_measures": [
            "Use certified disease-free seed and transplants.",
            "Avoid working in fields when foliage is wet to prevent mechanical spread.",
        ],
        "care_suggestions": [
            "Switch from overhead watering to drip irrigation.",
            "Consult an extension pathologist for regionally approved bactericide resistance management.",
        ],
    },
    "Early blight": {
        "overview": "Early blight (Alternaria solani) commonly develops first on older lower leaves of potato and tomato.",
        "symptoms": [
            "Dark brown circular lesions containing characteristic concentric 'target' rings.",
            "Surrounding yellowing that spreads across older foliage.",
        ],
        "preventive_measures": [
            "Rotate solanaceous crops (tomato, potato, pepper, eggplant) every 2–3 years.",
            "Mulch soil around plants to reduce rain-splash of soilborne spores onto lower leaves.",
        ],
        "care_suggestions": [
            "Prune heavily affected lower leaves and ensure adequate plant nutrition.",
            "Water at the root zone early in the morning so foliage stays dry.",
        ],
    },
    "Late blight": {
        "overview": "Late blight (Phytophthora infestans) is an aggressive oomycete disease favored by cool, humid, wet weather.",
        "symptoms": [
            "Large, irregular pale-green to dark water-soaked blotches on leaves and stems.",
            "White cottony growth on leaf undersides during humid mornings.",
        ],
        "preventive_measures": [
            "Plant certified blight-free tubers/transplants and destroy volunteer potato/tomato plants.",
            "Ensure wide row spacing and good drainage.",
        ],
        "care_suggestions": [
            "Isolate or remove infected plants promptly if caught early in small plots.",
            "Contact local agricultural extension immediately due to rapid regional spread risk.",
        ],
    },
    "Leaf scorch": {
        "overview": "Strawberry leaf scorch (Diplocarpon earliana) causes purplish-red spotting that can weaken runners and yield.",
        "symptoms": [
            "Numerous small irregular purplish spots on upper leaf surfaces.",
            "Leaves appear scorched and curled at margins in advanced infections.",
        ],
        "preventive_measures": [
            "Plant resistant strawberry cultivars and renew beds periodically.",
            "Avoid dense overcrowding and overhead evening watering.",
        ],
        "care_suggestions": [
            "Remove dead foliage after harvest renovation.",
            "Consult a horticultural specialist before selecting protective sprays.",
        ],
    },
    "Leaf Mold": {
        "overview": "Tomato leaf mold (Passalora fulva) primarily affects greenhouse and high-humidity tomato crops.",
        "symptoms": [
            "Pale greenish-yellow spots on upper leaf surfaces.",
            "Olive-green to grayish velvety mold patches directly underneath on the lower leaf surface.",
        ],
        "preventive_measures": [
            "Increase ventilation and reduce relative humidity below 85% in protected structures.",
            "Avoid wetting foliage during irrigation.",
        ],
        "care_suggestions": [
            "Space plants and remove lower leaves to encourage airflow.",
            "Select leaf-mold-resistant tomato cultivars for future plantings.",
        ],
    },
    "Septoria leaf spot": {
        "overview": "Septoria leaf spot (Septoria lycopersici) is a common foliar fungus on tomatoes in warm, humid weather.",
        "symptoms": [
            "Numerous small circular spots with dark brown borders and tan/gray centers.",
            "Yellowing and progressive defoliation starting from the bottom of the plant.",
        ],
        "preventive_measures": [
            "Rotate out of tomatoes and related weeds (nightshade) for at least 2–3 years.",
            "Use straw or plastic mulch to block soil splash.",
        ],
        "care_suggestions": [
            "Remove infected lower leaves cleanly and stake plants upright.",
            "Avoid handling wet plants.",
        ],
    },
    "Spider mites Two-spotted spider mite": {
        "overview": "Two-spotted spider mites are tiny sap-feeding arachnids that proliferate rapidly during hot, dry conditions.",
        "symptoms": [
            "Fine yellow or white stippling across upper leaf surfaces.",
            "Bronzing, webbing on leaf undersides, and drying foliage in heavy infestations.",
        ],
        "preventive_measures": [
            "Keep plants adequately watered to minimize drought stress.",
            "Avoid dusty conditions and unnecessary broad-spectrum sprays that harm natural predators.",
        ],
        "care_suggestions": [
            "Inspect leaf undersides with a hand lens for moving mites and fine webbing.",
            "Consult an integrated pest management (IPM) specialist for biological predator or soap/oil options.",
        ],
    },
    "Target Spot": {
        "overview": "Target spot (Corynespora cassiicola) causes concentric necrotic spots on tomato foliage in warm, humid conditions.",
        "symptoms": [
            "Small pinpoint water-soaked spots expanding into tan-brown concentric lesions.",
            "Yellow halos and premature leaf drop in the lower canopy.",
        ],
        "preventive_measures": [
            "Maintain good spacing, staking, and airflow through the canopy.",
            "Remove crop debris thoroughly at the end of the season.",
        ],
        "care_suggestions": [
            "Water at soil level and avoid prolonged leaf wetness.",
            "Consult an agronomist to distinguish Target Spot from Early Blight.",
        ],
    },
    "Tomato Yellow Leaf Curl Virus": {
        "overview": "Tomato Yellow Leaf Curl Virus (TYLCV) is a viral disease transmitted primarily by silverleaf whiteflies.",
        "symptoms": [
            "Upward curling and cupping of young leaves.",
            "Interveinal yellowing, stunted plant growth, and reduced fruit set.",
        ],
        "preventive_measures": [
            "Use virus-resistant tomato varieties and insect-proof netting in nurseries.",
            "Manage whitefly vectors early and remove nearby host weeds.",
        ],
        "care_suggestions": [
            "Rogue (remove and bag) severely infected young plants to reduce inoculum spread.",
            "Consult local extension services for regional whitefly IPM practices.",
        ],
    },
    "Tomato mosaic virus": {
        "overview": "Tomato mosaic virus (ToMV) is a highly stable mechanically transmitted tobamovirus.",
        "symptoms": [
            "Light- and dark-green mottling or mosaic patterns on leaves.",
            "Fern-like narrowing or distortion of young leaflets.",
        ],
        "preventive_measures": [
            "Use certified virus-free seed and resistant cultivars.",
            "Wash hands thoroughly with soap and sanitize tools before handling plants.",
        ],
        "care_suggestions": [
            "Avoid tobacco use near solanaceous crops.",
            "Isolate suspect plants and confirm via extension laboratory testing.",
        ],
    },
}


def get_recommendations(plant_name: str, disease_name: str, status: str) -> dict[str, Any]:
    """Return structured educational recommendations for the predicted plant and condition."""
    if status == "Uncertain":
        return {
            "overview": (
                "The image analysis could not reach a high-confidence classification for the selected plant. "
                "This may happen due to lighting glare, blurry focus, heavy background clutter, or an unsupported crop/condition."
            ),
            "symptoms": [
                "Visual features overlapped multiple classes or fell below the confidence threshold.",
            ],
            "preventive_measures": [
                "Capture a clear, well-lit close-up of a single leaf against a plain neutral background.",
                "Verify that the selected plant category matches the uploaded leaf.",
            ],
            "care_suggestions": [
                "Inspect multiple leaves on the plant for consistent patterns.",
                "Share photos directly with a local agricultural extension expert for verification.",
            ],
            "expert_notice": EXPERT_DISCLAIMER,
        }

    # Exact or case-insensitive lookup
    info = DISEASE_GUIDANCE.get(disease_name)
    if info is None:
        lower_map = {k.lower(): v for k, v in DISEASE_GUIDANCE.items()}
        info = lower_map.get(disease_name.lower())

    if info is None:
        info = {
            "overview": f"Detected foliar pattern associated with {disease_name} on {plant_name}.",
            "symptoms": [
                "Visible leaf discoloration, spotting, or surface texture variation detected during image segmentation.",
            ],
            "preventive_measures": [
                "Practice crop rotation and remove heavily compromised plant debris.",
                "Maintain proper plant spacing and root-zone irrigation to reduce prolonged leaf wetness.",
            ],
            "care_suggestions": [
                "Continue monitoring neighboring plants for similar symptoms.",
                "Document progression over 3–5 days and consult a local agronomist.",
            ],
        }

    return {
        "overview": info["overview"],
        "symptoms": list(info["symptoms"]),
        "preventive_measures": list(info["preventive_measures"]),
        "care_suggestions": list(info["care_suggestions"]),
        "expert_notice": EXPERT_DISCLAIMER,
    }
