{-# LANGUAGE OverloadedStrings #-}
module Main where
import Control.Exception (evaluate)
import Control.Monad (replicateM_, replicateM)
import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as C
import Data.IORef
import qualified Data.Talos.Ndjson as T
import Data.Text (Text)
import GHC.Clock (getMonotonicTimeNSec)
import System.Environment (getArgs)

query :: T.NdjsonQuery Text
query = T.whenFieldEq "shape" "circle" *> T.field "color"

type Counts = (Int,Int)

count :: B.ByteString -> Counts
count bytes = either (error . show) id (T.foldNdjsonQuery bytes query step (0,0))
  where
    step (!r,!b) color
      | color == "red" = (r+1,b)
      | color == "blue" = (r,b+1)
      | otherwise = error "unexpected color"

groups :: Int -> [B.ByteString] -> [B.ByteString]
groups _ [] = []
groups n xs = let (ys,zs) = splitAt n xs in C.unlines ys : groups n zs

-- Read the input reference inside each iteration so GHC cannot share a pure result.
{-# NOINLINE pass #-}
pass :: IORef [B.ByteString] -> IO Counts
pass ref = do
  chunks <- readIORef ref
  let add (!r,!b) bytes = let (!x,!y) = count bytes in (r+x,b+y)
      (!red,!blue) = foldl' add (0,0) chunks
  evaluate (red,blue)

timed :: IORef [B.ByteString] -> Counts -> IO Double
timed ref expected = do
  start <- getMonotonicTimeNSec
  actual <- pass ref
  if actual /= expected then error "unstable counts" else pure ()
  end <- getMonotonicTimeNSec
  pure (fromIntegral (end-start) / 1e6)

main :: IO ()
main = do
  [file,width,trials] <- getArgs
  input <- B.readFile file
  let records = C.lines input
      batches = groups (read width) records
  ref <- newIORef batches
  expected <- pass ref
  replicateM_ 2 (pass ref)
  durations <- replicateM (read trials) (timed ref expected)
  print durations
  print (map count batches)
  print (map (count . (\s -> C.snoc s '\n')) records)
