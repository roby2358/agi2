# Recursive sample (two-head open-item circuit)

Fixed inputs from example.txt. Each reply enters the next turn.
Head 1's top-3 open items before each reply are shown in brackets.

## baseline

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

## open_head_ungated

~~~text
> Lily has an apple. What could Lily do?
  [gate=1.00 | open=letter:0.49, give:0.12, sees:0.10]
+ timmy felt bad for the door open and sees the red ball was going to give tim the letter said that if she could
> What if she wants to share it with Ben?
  [gate=1.00 | open=letter:0.28, no:0.21, wants:0.21]
+ lily explained, " look, mommy said no.
> He says he isn't hungry. Now what?
  [gate=1.00 | open=crystal:0.86, hungry:0.04, isn't:0.02]
+ let's go look for your crystal. "
> /reset
> I lost my little boat in the river.
  [gate=1.00 | open=birds:0.31, baby:0.19, share:0.11]
+ the frog said, " mommy, can you help me share your baby birds felt sad again. "
> Can you help me find it?
  [gate=1.00 | open=birds:0.23, baby:0.14, find:0.09]
+ " ben said yes, please! "
> I can see something red by the bridge.
  [gate=1.00 | open=present:0.72, give:0.10, by:0.03]
+ i want this bone, i will give you a present for you! "
~~~

## open_head_gated

~~~text
> Lily has an apple. What could Lily do?
  [gate=0.46 | open=medicine:0.75, make:0.04, gave:0.04]
+ i will tell my mom says yes, tim said hello to lily, let's finish quickly gave him some medicine to make her
> What if she wants to share it with Ben?
  [gate=0.57 | open=melting:0.79, sunglasses:0.15, give:0.02]
+ anna nodded and said " please give me your sunglasses are melting! "
> He says he isn't hungry. Now what?
  [gate=0.58 | open=sunglasses:0.22, great:0.21, this:0.06]
+ it's okay, maybe i can only look at this great friend. "
> /reset
> I lost my little boat in the river.
  [gate=0.50 | open=river:0.42, hat:0.40, find:0.04]
+ you can help you find your hat? "
> Can you help me find it?
  [gate=0.45 | open=caterpillar:0.63, keep:0.12, mr:0.10]
+ " lily said no thank you, thank you, mr caterpillar would keep him? "
> I can see something red by the bridge.
  [gate=0.53 | open=bull:0.81, showed:0.06, friends:0.02]
+ tim asked tom if he could do anything you want to see the parade, the yellow bull showed it to her friends and
~~~

## open_head_sharp

~~~text
> Lily has an apple. What could Lily do?
  [gate=0.23 | open=filthy:0.89, share:0.03, apple:0.02]
+ anna says, " let's share this toy is so filthy!
> What if she wants to share it with Ben?
  [gate=0.34 | open=toes:0.91, okay:0.03, dirty:0.01]
+ anna says, " okay, sweetie, we can get lost or dirty toes are you okay? "
> He says he isn't hungry. Now what?
  [gate=0.27 | open=toes:0.69, isn't:0.13, says:0.06]
+ ben says.
> /reset
> I lost my little boat in the river.
  [gate=0.28 | open=river:0.42, hat:0.40, find:0.04]
+ you can help you find your hat? "
> Can you help me find it?
  [gate=0.25 | open=fix:0.45, river:0.21, toy:0.09]
+ she said, " i'll help you find your mom fix my toy! "
> I can see something red by the bridge.
  [gate=0.30 | open=helper:0.81, bridge:0.08, good:0.02]
+ timmy said sorry to the man said, " yes, i will be a good helper. "
~~~
