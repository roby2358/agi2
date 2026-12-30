# Recursive sample (ex117e 2x2 factorial: A, B, C, D)

Fixed inputs from example.txt. Each reply enters the next turn.

## Variant A

~~~text
> Lily has an apple. What could Lily do?
+ anna says, " let's share this toy is so filthy!
> What if she wants to share it with Ben?
+ anna is upset and asked if he had to stop him from the heat, " i will give you my crystal! "
> He says he isn't hungry. Now what?
+ sara likes to dress up in no time.
> /reset
> I lost my little boat in the river.
+ you are my love " do you want? "
> Can you help me find it?
+ she said, " i'll help you find your mom to buy a present for you jane answered, " i will help you
> I can see something red by the bridge.
+ " i am sad because i don't want to wear the tie to play with him.
~~~

## Variant B

~~~text
> Lily has an apple. What could Lily do?
  [gate=0.58 | open_before=]
+ tom said yes, i do! "
> What if she wants to share it with Ben?
  [gate=0.56 | open_before=tom:0.14, could:0.13, do:0.13]
+ " ben says, " let's go have fun.
> He says he isn't hungry. Now what?
  [gate=0.50 | open_before=fun:0.53, have:0.22, if:0.08]
+ i will be sorry. "
> /reset
> I lost my little boat in the river.
  [gate=0.53 | open_before=]
+ you can do magic! "
> Can you help me find it?
  [gate=0.52 | open_before=magic:0.44, do:0.16, can:0.08]
+ " lily said yes, please! "
> I can see something red by the bridge.
  [gate=0.50 | open_before=magic:0.17, me:0.16, find:0.14]
+ " i am hungry and asked her mommy said no, thank you for letting me play with you? "
~~~

## Variant C

~~~text
> Lily has an apple. What could Lily do?
  [gate=0.00 | open_before=]
+ her mom smiled and said thank you, anna was do you want to learn his apple what is your name? "
> What if she wants to share it with Ben?
  [gate=0.00 | open_before=apple:0.24, name:0.12, learn:0.11]
+ spot did your room apple said ben looked handsome want a cap if i will help you get this number the want some cake
> He says he isn't hungry. Now what?
  [gate=0.00 | open_before=cake:0.07, some:0.06, get:0.06]
+ ben said, " can i play number? says, " oh no, i will lend you my staff says.
> /reset
> I lost my little boat in the river.
  [gate=0.00 | open_before=]
+ tom said, " your wish is i will give you back lost my way home, he would be just i will do
> Can you help me find it?
  [gate=0.00 | open_before=do:0.09, will:0.07, just:0.06]
+ " tom said goodbye to sarah and said, " let's lock me my ball you my language was blue and help each other
> I can see something red by the bridge.
  [gate=0.00 | open_before=blue:0.09, lock:0.09, other:0.06]
+ " i am max see if the wallet. see what we wish come true see the whole city to pull the nail i
~~~

## Variant D

~~~text
> Lily has an apple. What could Lily do?
  [gate=0.57 | open_before=]
+ she asked her mommy said no, i love you, sleepy what you're making apple. an idea.
> What if she wants to share it with Ben?
  [gate=0.54 | open_before=mommy:0.18, making:0.14, apple:0.08]
+ anna asked mommy if if she can fold this story is to be rude ben said, " yes, please, don't worry
> He says he isn't hungry. Now what?
  [gate=0.53 | open_before=if:0.46, mommy:0.25, is:0.05]
+ " i am ben mommy was right and promised to come down mommy said, " i am just if you're just be can
> /reset
> I lost my little boat in the river.
  [gate=0.53 | open_before=]
+ tim was so scared, just like a world lost your friend? " i know! my toy? " i don't know
> Can you help me find it?
  [gate=0.50 | open_before=toy:0.35, my:0.07, know:0.07]
+ she said, " these are my friend, tim went to the boy said, " mia says.
> I can see something red by the bridge.
  [gate=0.49 | open_before=find:0.08, says:0.08, went:0.08]
+ max thought about i can help you get this lock me carry this i can find new things by how see the alligator swim
~~~
