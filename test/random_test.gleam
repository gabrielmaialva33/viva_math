//// The same seed gives the same numbers on Erlang and on JavaScript. The
//// expected values come from OTP's `rand` with algorithm exsss.

import gleam/int
import gleeunit/should
import viva_math/random.{type Seed}

pub fn streams_match_otp_test() {
  let seed = random.from_int(42)
  let #(u, seed) = random.uniform(seed)
  let #(z, seed) = random.standard_normal(seed)
  let assert Ok(#(n, seed)) = random.integer(seed, 1000)
  let #(far, _) = random.uniform(random.jump(seed))
  should.equal(#(u, z, n, far), #(
    0.36723014783246216,
    -1.900974752165648,
    615,
    0.8241807530430467,
  ))
}

/// Long enough to visit the slow paths of both samplers.
pub fn long_streams_match_otp_test() {
  should.equal(total(random.standard_normal), 62.27237666934393)
  should.equal(total(random.uniform), 5020.266289128539)
}

fn total(draw: fn(Seed) -> #(Float, Seed)) -> Float {
  let #(sum, _) =
    int.range(0, 10_000, #(0.0, random.from_int(42)), fn(acc, _) {
      let #(x, seed) = draw(acc.1)
      #(acc.0 +. x, seed)
    })
  sum
}
