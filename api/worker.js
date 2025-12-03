// TRAINED MODEL COEFFICIENTS (extracted from model.pkl)
// Percentile model (LinearRegression with PolynomialFeatures degree=2)
const PERCENTILE_INTERCEPT = -25.564027743961084;
const PERCENTILE_COEF = [
    0.0,                          // bias (ignored)
    0.5650968433783654,           // marks
    0.18836561445943464,          // physics
    0.1883656144594347,           // chemistry
    0.1883656144594347,           // maths
    -0.000728587649489798,        // marks^2
    -0.000242862549809153,        // marks*physics
    -0.000242862549809153,        // marks*chemistry
    -0.000242862549809153,        // marks*maths
    -8.095418326654891e-05,       // physics^2
    -8.095418326654891e-05,       // physics*chemistry
    -8.095418326654891e-05,       // physics*maths
    -8.095418326837384e-05,       // chemistry^2
    -8.09541832683322e-05,        // chemistry*maths
    -8.095418326867221e-05        // maths^2
];

// Rank model (LinearRegression with PolynomialFeatures degree=2)
const RANK_INTERCEPT = 1285967.626283201;
const RANK_COEF = [
    0.0,                          // bias (ignored)
    -5880.358275542128,           // marks
    -1960.119425180496,           // physics
    -1960.119425180496,           // chemistry
    -1960.119425180496,           // maths
    7.79745309010741,             // marks^2
    2.5991510298194953,           // marks*physics
    2.5991510298194953,           // marks*chemistry
    2.5991510298194953,           // marks*maths
    0.866383676573605,            // physics^2
    0.866383676573605,            // physics*chemistry
    0.866383676573605,            // physics*maths
    0.8663836765925907,           // chemistry^2
    0.866383676592136,            // chemistry*maths
    0.8663836765956603            // maths^2
];

// POLYNOMIAL FEATURE TRANSFORMER (degree=2)
function polynomialFeatures(marks, physics, chemistry, maths) {
    // Generates: [1, x1, x2, x3, x4, x1^2, x1*x2, x1*x3, x1*x4, x2^2, x2*x3, x2*x4, x3^2, x3*x4, x4^2]
    return [
        1,                              // bias term
        marks,                          // x1
        physics,                        // x2
        chemistry,                      // x3
        maths,                          // x4
        marks * marks,                  // x1^2
        marks * physics,                // x1*x2
        marks * chemistry,              // x1*x3
        marks * maths,                  // x1*x4
        physics * physics,              // x2^2
        physics * chemistry,            // x2*x3
        physics * maths,                // x2*x4
        chemistry * chemistry,          // x3^2
        chemistry * maths,              // x3*x4
        maths * maths                   // x4^2
    ];
}

// ============================================================
// PREDICTION FUNCTION (uses trained model)
// ============================================================
function predict(marks, physics, chemistry, maths) {
    // Generate polynomial features
    const features = polynomialFeatures(marks, physics, chemistry, maths);
    
    // Calculate percentile: intercept + sum(coef[i] * feature[i])
    let percentile = PERCENTILE_INTERCEPT;
    for (let i = 0; i < PERCENTILE_COEF.length; i++) {
        percentile += PERCENTILE_COEF[i] * features[i];
    }
    
    // Calculate rank: intercept + sum(coef[i] * feature[i])
    let rank = RANK_INTERCEPT;
    for (let i = 0; i < RANK_COEF.length; i++) {
        rank += RANK_COEF[i] * features[i];
    }
    
    // Clamp values to valid ranges
    percentile = Math.max(0, Math.min(99.99, percentile));
    rank = Math.max(1, Math.round(rank));
    
    return { percentile, rank };
}

// ============================================================
// CLOUDFLARE WORKER HANDLER
// ============================================================
export default {
    async fetch(request, env, ctx) {
        // Handle CORS preflight
        if (request.method === 'OPTIONS') {
            return new Response(null, {
                headers: {
                    'Access-Control-Allow-Origin': '*',
                    'Access-Control-Allow-Methods': 'POST, GET, OPTIONS',
                    'Access-Control-Allow-Headers': 'Content-Type',
                },
            });
        }

        const url = new URL(request.url);
        
        // Health check
        if (url.pathname === '/health' || url.pathname === '/') {
            return new Response(JSON.stringify({ 
                status: 'ok', 
                service: 'JEE Predictor API',
                model: 'Polynomial Regression (degree=2)',
                trained_on: '100 samples from jee_data.csv'
            }), {
                headers: { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' },
            });
        }

        // Predict endpoint
        if (url.pathname === '/predict' && request.method === 'POST') {
            try {
                const body = await request.json();
                const marks = Number(body.marks) || 0;
                const physics = Number(body.physics) || 0;
                const chemistry = Number(body.chemistry) || 0;
                const maths = Number(body.maths) || 0;

                // Use trained model for prediction
                const { percentile, rank } = predict(marks, physics, chemistry, maths);

                return new Response(JSON.stringify({
                    percentile: Math.round(percentile * 100) / 100,
                    rank: rank,
                    marks,
                    physics,
                    chemistry,
                    maths
                }), {
                    headers: { 
                        'Content-Type': 'application/json',
                        'Access-Control-Allow-Origin': '*'
                    },
                });
            } catch (error) {
                return new Response(JSON.stringify({ error: error.message }), {
                    status: 500,
                    headers: { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' },
                });
            }
        }

        return new Response('Not Found', { status: 404 });
    },
};
